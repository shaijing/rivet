use crate::tensor::PyTensor;
use pyo3::prelude::*;

#[pyfunction]
pub(crate) fn cuda_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        rivet_core::cuda_device_count()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(index=0))]
    fn cuda(&self, py: Python<'_>, index: usize) -> PyResult<Self> {
        #[cfg(feature = "cuda")]
        {
            py.detach(|| self.inner.cuda(index))
                .map(Self::from)
                .map_err(super::tensor::transfer_error)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (py, index);
            Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Rivet was built without the cuda feature",
            ))
        }
    }
    fn cpu(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.cpu())
            .map(Self::from)
            .map_err(crate::error::to_py_err)
    }
}
