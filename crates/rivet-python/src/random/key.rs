use crate::{
    error::to_py_err,
    tensor::{PyTensor, dtype_from_name},
};
use pyo3::{exceptions::PyValueError, prelude::*};
use rivet_core::{Device, Error, RandomKey};

fn sampling_error(error: Error) -> PyErr {
    match error {
        Error::InvalidArgument { .. } | Error::ShapeElementCountOverflow => {
            PyValueError::new_err(error.to_string())
        }
        _ => to_py_err(error),
    }
}

/// Immutable random stream. Sampling twice with the same key replays the
/// same values. Split the key or fold in a logical ID for a new stream.
/// Eager vmap applies its randomness policy to each draw, outer lane first.
#[pyclass(name = "RandomKey", module = "rivet", frozen, eq, hash)]
#[derive(PartialEq, Eq, Hash)]
pub(crate) struct PyRandomKey(pub(crate) RandomKey);

#[pymethods]
impl PyRandomKey {
    #[new]
    fn new(seed: u64) -> Self {
        Self(RandomKey::new(seed))
    }

    /// Pass this integer to RandomKey to reconstruct the stream.
    #[getter]
    fn state(&self) -> u64 {
        self.0.state()
    }

    /// Derive the same child stream as Generator.fork(stream).
    fn fold_in(&self, stream: u64) -> Self {
        Self(self.0.fold_in(stream))
    }

    /// Return children with stream IDs from zero through count - 1.
    #[pyo3(signature = (count=2))]
    fn split(&self, py: Python<'_>, count: usize) -> PyResult<Vec<Self>> {
        py.detach(|| self.0.split(count))
            .map(|keys| keys.into_iter().map(Self).collect())
            .map_err(sampling_error)
    }

    /// Sample floating-point values uniformly from [0, 1).
    #[pyo3(signature = (shape, *, dtype="float32"))]
    fn uniform(&self, py: Python<'_>, shape: Vec<usize>, dtype: &str) -> PyResult<PyTensor> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.0.uniform(shape, dtype, &Device::Cpu))
            .map(PyTensor::from)
            .map_err(sampling_error)
    }

    /// Sample standard normal floating-point values.
    #[pyo3(signature = (shape, *, dtype="float32"))]
    fn normal(&self, py: Python<'_>, shape: Vec<usize>, dtype: &str) -> PyResult<PyTensor> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.0.normal(shape, dtype, &Device::Cpu))
            .map(PyTensor::from)
            .map_err(sampling_error)
    }
}
