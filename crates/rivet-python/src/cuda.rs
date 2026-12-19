use pyo3::prelude::*;

use crate::tensor::PyTensor;

#[pyfunction]
pub(crate) fn cuda_device_count() -> PyResult<usize> {
    rivet_core::cuda_device_count().map_err(crate::error::to_py_err)
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(index=0))]
    fn cuda(&self, py: Python<'_>, index: usize) -> PyResult<Self> {
        py.detach(|| self.inner.cuda(index))
            .map(Self::from)
            .map_err(super::tensor::transfer_error)
    }
    fn host(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.host())
            .map(Self::from)
            .map_err(crate::error::to_py_err)
    }
    fn cpu(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.cpu())
            .map(Self::from)
            .map_err(crate::error::to_py_err)
    }
}
