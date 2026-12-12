//! CUDA bindings. Importing this module never opens a CUDA context.
use crate::{
    complex::PyComplexTensor,
    error::to_py_err,
    tensor::{PyTensor, dtype_from_name, spectral::parse_norm},
};
use pyo3::{prelude::*, types::PyTuple};
use rivet_core::{CudaComplexTensor, CudaDevice, CudaEvent, CudaStats, CudaTensor};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCudaDevice>()?;
    m.add_class::<PyCudaEvent>()?;
    m.add_class::<PyCudaStats>()?;
    m.add_class::<PyCudaTensor>()?;
    m.add_class::<PyCudaComplexTensor>()
}

#[pyclass(name = "CudaDevice", module = "rivet", frozen)]
pub(crate) struct PyCudaDevice {
    pub(crate) inner: CudaDevice,
}
impl From<CudaDevice> for PyCudaDevice {
    fn from(inner: CudaDevice) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "CudaEvent", module = "rivet", frozen)]
pub(crate) struct PyCudaEvent(CudaEvent);
#[pyclass(name = "CudaStats", module = "rivet", frozen, get_all)]
pub(crate) struct PyCudaStats {
    upload_bytes: usize,
    download_bytes: usize,
    copy_bytes: usize,
    allocations: usize,
    live_bytes: usize,
    peak_bytes: usize,
    kernels: usize,
    synchronizations: usize,
}
impl From<CudaStats> for PyCudaStats {
    fn from(s: CudaStats) -> Self {
        Self {
            upload_bytes: s.upload_bytes,
            download_bytes: s.download_bytes,
            copy_bytes: s.copy_bytes,
            allocations: s.allocations,
            live_bytes: s.live_bytes,
            peak_bytes: s.peak_bytes,
            kernels: s.kernels,
            synchronizations: s.synchronizations,
        }
    }
}

#[pyclass(name = "CudaTensor", module = "rivet", frozen)]
pub(crate) struct PyCudaTensor {
    pub(crate) inner: CudaTensor,
}
impl From<CudaTensor> for PyCudaTensor {
    fn from(inner: CudaTensor) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "CudaComplexTensor", module = "rivet", frozen)]
pub(crate) struct PyCudaComplexTensor {
    pub(crate) inner: CudaComplexTensor,
}
impl From<CudaComplexTensor> for PyCudaComplexTensor {
    fn from(inner: CudaComplexTensor) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyCudaEvent {
    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.0.synchronize()).map_err(to_py_err)
    }
    fn is_complete(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_complete()).map_err(to_py_err)
    }
}

#[pymethods]
impl PyCudaDevice {
    #[new]
    #[pyo3(signature=(ordinal=0))]
    fn new(py: Python<'_>, ordinal: usize) -> PyResult<Self> {
        py.detach(|| CudaDevice::new(ordinal))
            .map(Self::from)
            .map_err(to_py_err)
    }
    #[staticmethod]
    fn count(py: Python<'_>) -> PyResult<usize> {
        py.detach(CudaDevice::count).map_err(to_py_err)
    }
    #[getter]
    fn ordinal(&self) -> usize {
        self.inner.ordinal()
    }
    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.name()).map_err(to_py_err)
    }
    #[getter]
    fn has_async_alloc(&self) -> bool {
        self.inner.has_async_alloc()
    }
    fn pool_bytes(&self, py: Python<'_>) -> PyResult<(u64, u64)> {
        py.detach(|| self.inner.pool_bytes()).map_err(to_py_err)
    }
    fn same_context(&self, other: &Self) -> bool {
        self.inner.same_context(&other.inner)
    }
    fn fork(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.fork())
            .map(Self::from)
            .map_err(to_py_err)
    }
    fn record_event(&self, py: Python<'_>) -> PyResult<PyCudaEvent> {
        py.detach(|| self.inner.record_event())
            .map(PyCudaEvent)
            .map_err(to_py_err)
    }
    fn wait(&self, py: Python<'_>, event: &PyCudaEvent) -> PyResult<()> {
        py.detach(|| self.inner.wait(&event.0)).map_err(to_py_err)
    }
    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.synchronize()).map_err(to_py_err)
    }
    fn stats(&self) -> PyCudaStats {
        self.inner.stats().into()
    }
    fn upload(&self, py: Python<'_>, tensor: &PyTensor) -> PyResult<PyCudaTensor> {
        py.detach(|| self.inner.upload(&tensor.inner))
            .map(PyCudaTensor::from)
            .map_err(to_py_err)
    }
    fn upload_complex(
        &self,
        py: Python<'_>,
        tensor: &PyComplexTensor,
    ) -> PyResult<PyCudaComplexTensor> {
        py.detach(|| self.inner.upload_complex(&tensor.inner))
            .map(PyCudaComplexTensor::from)
            .map_err(to_py_err)
    }
    #[pyo3(signature=(shape,*,dtype="float32"))]
    fn zeros(&self, py: Python<'_>, shape: Vec<usize>, dtype: &str) -> PyResult<PyCudaTensor> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.inner.zeros(shape, dtype))
            .map(PyCudaTensor::from)
            .map_err(to_py_err)
    }
}

#[pymethods]
impl PyCudaTensor {
    #[getter]
    fn device(&self) -> PyCudaDevice {
        self.inner.device().clone().into()
    }
    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.dims().iter().copied())
    }
    #[getter]
    fn size(&self) -> usize {
        self.inner.elem_count()
    }
    #[getter]
    fn storage_bytes(&self) -> usize {
        self.inner.storage_bytes()
    }
    #[getter]
    fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }
    fn detach(&self) -> Self {
        self.inner.detach().into()
    }
    fn to_cpu(&self, py: Python<'_>) -> PyResult<PyTensor> {
        py.detach(|| self.inner.to_cpu())
            .map(PyTensor::from)
            .map_err(to_py_err)
    }
    fn copy_to(&self, py: Python<'_>, device: &PyCudaDevice) -> PyResult<Self> {
        py.detach(|| self.inner.copy_to(&device.inner))
            .map(Self::from)
            .map_err(to_py_err)
    }
}

#[pymethods]
impl PyCudaComplexTensor {
    #[staticmethod]
    fn from_packed(tensor: &PyCudaTensor) -> PyResult<Self> {
        CudaComplexTensor::from_packed(tensor.inner.clone())
            .map(Self::from)
            .map_err(to_py_err)
    }
    #[getter]
    fn packed(&self) -> PyCudaTensor {
        self.inner.packed().clone().into()
    }
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.dims().iter().copied())
    }
    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }
    #[getter]
    fn device(&self) -> PyCudaDevice {
        self.inner.device().clone().into()
    }
    fn to_cpu(&self, py: Python<'_>) -> PyResult<PyComplexTensor> {
        py.detach(|| self.inner.to_cpu())
            .map(PyComplexTensor::from)
            .map_err(to_py_err)
    }
    fn copy_to(&self, py: Python<'_>, device: &PyCudaDevice) -> PyResult<Self> {
        py.detach(|| self.inner.copy_to(&device.inner))
            .map(Self::from)
            .map_err(to_py_err)
    }
    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn fft(&self, py: Python<'_>, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        let norm = parse_norm(norm)?;
        py.detach(|| self.inner.fft(dim, n, norm))
            .map(Self::from)
            .map_err(to_py_err)
    }
    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn ifft(&self, py: Python<'_>, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        let norm = parse_norm(norm)?;
        py.detach(|| self.inner.ifft(dim, n, norm))
            .map(Self::from)
            .map_err(to_py_err)
    }
    #[pyo3(signature=(dim=-1,norm="backward",*,inverse=false))]
    fn fft_adjoint(&self, py: Python<'_>, dim: isize, norm: &str, inverse: bool) -> PyResult<Self> {
        let norm = parse_norm(norm)?;
        py.detach(|| self.inner.fft_adjoint(dim, norm, inverse))
            .map(Self::from)
            .map_err(to_py_err)
    }
}
