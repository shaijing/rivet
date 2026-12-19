use std::{collections::BTreeMap, path::PathBuf};

use crate::tensor::*;

fn file_error(error: Error) -> PyErr {
    match error {
        Error::TensorIo(e) => e.into(),
        Error::TensorFormat(message) => PyValueError::new_err(message),
        e => input_error(e),
    }
}

type Archive = BTreeMap<String, Tensor>;
type Output = BTreeMap<String, PyTensor>;

fn inputs(tensors: BTreeMap<String, PyRef<'_, PyTensor>>) -> Archive {
    tensors
        .into_iter()
        .map(|(name, t)| (name, t.inner.clone()))
        .collect()
}

fn outputs(result: rivet_core::Result<Archive>) -> PyResult<Output> {
    Ok(result
        .map_err(file_error)?
        .into_iter()
        .map(|(name, t)| (name, t.into()))
        .collect())
}

#[pymethods]
impl PyTensor {
    #[staticmethod]
    fn read_npy(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(|| Tensor::read_npy(path))
            .map(Self::from)
            .map_err(file_error)
    }

    #[staticmethod]
    fn from_npy_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        py.detach(|| Tensor::from_npy_bytes(data))
            .map(Self::from)
            .map_err(file_error)
    }

    fn write_npy(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.inner.write_npy(path)).map_err(file_error)
    }

    #[staticmethod]
    fn read_npz(py: Python<'_>, path: PathBuf) -> PyResult<Output> {
        outputs(py.detach(|| Tensor::read_npz(path)))
    }

    #[staticmethod]
    #[pyo3(signature=(path,tensors,*,compressed=false))]
    fn write_npz(
        py: Python<'_>,
        path: PathBuf,
        tensors: BTreeMap<String, PyRef<'_, Self>>,
        compressed: bool,
    ) -> PyResult<()> {
        let tensors = inputs(tensors);
        py.detach(|| Tensor::write_npz(path, &tensors, compressed))
            .map_err(file_error)
    }

    #[staticmethod]
    fn read_safetensors(py: Python<'_>, path: PathBuf) -> PyResult<Output> {
        outputs(py.detach(|| Tensor::read_safetensors(path)))
    }

    #[staticmethod]
    fn from_safetensors_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Output> {
        outputs(py.detach(|| Tensor::from_safetensors_bytes(data)))
    }

    #[staticmethod]
    fn write_safetensors(
        py: Python<'_>,
        path: PathBuf,
        tensors: BTreeMap<String, PyRef<'_, Self>>,
    ) -> PyResult<()> {
        let tensors = inputs(tensors);
        py.detach(|| Tensor::write_safetensors(path, &tensors))
            .map_err(file_error)
    }
}
