use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use rivet_vision::api::{
    ArrowImageDataset, ImageBatch, ImageDataLoader, ImagePipeline, empty_image_batch,
    invalid_argument,
};

use crate::dataset::PyArrowDataset;
use crate::dlpack::PyDLPackTensor;
use crate::dtype;
use crate::error::to_py_err;
use crate::numpy::tensor_to_numpy;

#[pyclass(name = "_DataLoader")]
pub(crate) struct PyDataLoader {
    inner: Option<ImageDataLoader>,
    prefetched: Option<std::sync::Mutex<rivet_vision::PrefetchedImageLoader>>,
    views: usize,
    tensor_ir_segments: usize,
}

impl PyDataLoader {
    pub(crate) fn from_inner(inner: ImageDataLoader) -> Self {
        Self {
            views: inner.info.views_per_sample,
            tensor_ir_segments: inner.tensor_ir_segments(),
            inner: Some(inner),
            prefetched: None,
        }
    }

    fn pull(
        &mut self,
        device: &rivet_core::Device,
    ) -> rivet_vision::api::VisionResult<Option<ImageBatch>> {
        let Some(loader) = &mut self.prefetched else {
            return self
                .inner
                .as_mut()
                .expect("live data loader")
                .next_batch_on(device);
        };
        let Some(batch) = loader
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .next_batch()?
        else {
            return Ok(None);
        };
        if batch.images.device() == device && batch.labels.device() == device {
            Ok(Some(batch))
        } else {
            batch.to_device(device).map(Some)
        }
    }
}

impl Drop for PyDataLoader {
    fn drop(&mut self) {
        let mut inner = Some((self.inner.take(), self.prefetched.take()));
        // Native workers may need to attach to finish an in-flight callback.
        Python::try_attach(|py| py.detach(|| drop(inner.take())));
    }
}

#[pymethods]
impl PyDataLoader {
    #[new]
    fn new(dataset: &PyArrowDataset, batch_size: usize) -> PyResult<Self> {
        Ok(Self::from_inner(
            ImagePipeline::new(Arc::clone(&dataset.inner))
                .decode_image()
                .batch(batch_size, false)
                .compile()
                .map_err(to_py_err)?,
        ))
    }

    #[getter]
    fn tensor_ir_segments(&self) -> usize {
        self.tensor_ir_segments
    }

    #[pyo3(signature = (device, depth=None))]
    fn prefetch_to_device(
        &mut self,
        py: Python<'_>,
        device: &str,
        depth: Option<usize>,
    ) -> PyResult<()> {
        let device = crate::tensor::device_from_name(device)?;
        let depth = match depth {
            Some(depth) => depth,
            None => self
                .inner
                .as_ref()
                .ok_or_else(|| to_py_err(invalid_argument("device prefetch already enabled")))?
                .recommended_device_prefetch(&device),
        };
        if depth == 0 {
            return Ok(());
        }
        let inner = self
            .inner
            .take()
            .ok_or_else(|| to_py_err(invalid_argument("device prefetch already enabled")))?;
        let loader = py
            .detach(move || inner.prefetch_to_device(device, depth))
            .map_err(to_py_err)?;
        self.prefetched = Some(std::sync::Mutex::new(loader));
        Ok(())
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let batch = py
            .detach(|| self.pull(&rivet_core::Device::Cpu))
            .map_err(to_py_err)?;

        batch
            .map(|batch| {
                let count = self.views;
                let source_count = batch.images.dims()[0] / count;
                annotate_views(py, image_batch_to_py(py, batch)?, count, source_count)
            })
            .transpose()
    }

    fn next_tensors(&mut self, py: Python<'_>, device: &str) -> PyResult<Option<Py<PyDict>>> {
        let device = crate::tensor::device_from_name(device)?;
        let batch = py.detach(|| self.pull(&device)).map_err(to_py_err)?;
        batch
            .map(|batch| {
                let count = self.views;
                let source_count = batch.images.dims()[0] / count;
                annotate_views(
                    py,
                    image_batch_handles(py, batch, true)?,
                    count,
                    source_count,
                )
            })
            .transpose()
    }

    fn next_dlpack(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let batch = py
            .detach(|| self.pull(&rivet_core::Device::Cpu))
            .map_err(to_py_err)?;
        batch
            .map(|batch| {
                let count = self.views;
                let source_count = batch.images.dims()[0] / count;
                annotate_views(py, image_batch_to_dlpack(py, batch)?, count, source_count)
            })
            .transpose()
    }
}

/// Read Hugging Face Arrow IPC files and return a decoded RGB image batch.
#[pyfunction]
#[pyo3(signature = (arrow_files, batch_size, start=0, image_column="img", label_column="label"))]
pub(crate) fn read_image_batch(
    py: Python<'_>,
    arrow_files: Vec<PathBuf>,
    batch_size: usize,
    start: usize,
    image_column: &str,
    label_column: &str,
) -> PyResult<Py<PyDict>> {
    if arrow_files.is_empty() {
        return Err(to_py_err(invalid_argument("arrow_files must not be empty")));
    }

    let dataset = Arc::new(
        ArrowImageDataset::new(
            arrow_files,
            image_column.to_string(),
            label_column.to_string(),
        )
        .map_err(to_py_err)?,
    );
    let mut loader = ImagePipeline::new(dataset)
        .decode_image()
        .batch(batch_size, false)
        .compile_from(start)
        .map_err(to_py_err)?;
    let batch = match loader.next_batch().map_err(to_py_err)? {
        Some(batch) => batch,
        None => empty_image_batch().map_err(to_py_err)?,
    };

    image_batch_to_py(py, batch)
}

pub(super) fn image_batch_to_py(py: Python<'_>, batch: ImageBatch) -> PyResult<Py<PyDict>> {
    let ImageBatch {
        images,
        labels,
        axis_order,
    } = batch;
    let label_shape = labels.dims().to_vec();
    let label_dtype = dtype::name(labels.dtype());
    let dtype = images.dtype();
    let shape = images.dims().to_vec();
    let images = tensor_to_numpy(py, images)?;
    let labels = tensor_to_numpy(py, labels)?;

    let out = PyDict::new(py);
    out.set_item("images", images)?;
    out.set_item("labels", labels)?;
    out.set_item("shape", &shape)?;
    out.set_item("dtype", dtype::name(dtype))?;
    out.set_item("layout", axis_order.batch_as_str())?;
    if label_shape.len() == 2 {
        out.set_item("labels_shape", label_shape)?;
        out.set_item("labels_dtype", label_dtype)?;
    }

    Ok(out.into())
}

pub(crate) fn image_batch_to_dlpack(py: Python<'_>, batch: ImageBatch) -> PyResult<Py<PyDict>> {
    image_batch_handles(py, batch, false)
}
fn image_batch_handles(py: Python<'_>, batch: ImageBatch, tensors: bool) -> PyResult<Py<PyDict>> {
    let ImageBatch {
        images,
        labels,
        axis_order,
    } = batch;
    let label_shape = labels.dims().to_vec();
    let label_dtype = dtype::name(labels.dtype());
    let shape = images.dims().to_vec();
    let dtype_name = dtype::name(images.dtype());
    let out = PyDict::new(py);
    if tensors {
        out.set_item(
            "images",
            Py::new(py, crate::tensor::PyTensor::from(images))?,
        )?;
        out.set_item(
            "labels",
            Py::new(py, crate::tensor::PyTensor::from(labels))?,
        )?;
    } else {
        out.set_item("images", Py::new(py, PyDLPackTensor::new(images))?)?;
        out.set_item("labels", Py::new(py, PyDLPackTensor::new(labels))?)?;
    }
    out.set_item("shape", shape)?;
    out.set_item("dtype", dtype_name)?;
    out.set_item("layout", axis_order.batch_as_str())?;
    if label_shape.len() == 2 {
        out.set_item("labels_shape", label_shape)?;
        out.set_item("labels_dtype", label_dtype)?;
    }
    Ok(out.into())
}

fn annotate_views(
    py: Python<'_>,
    batch: Py<PyDict>,
    views: usize,
    sources: usize,
) -> PyResult<Py<PyDict>> {
    if views > 1 {
        batch.bind(py).set_item("views_per_sample", views)?;
        batch.bind(py).set_item("source_batch_size", sources)?;
    }
    Ok(batch)
}
