use crate::{error::to_py_err, random::PyRandomKey, tensor::PyTensor};
use pyo3::{exceptions::PyTypeError, prelude::*};
use rivet_nn::ModuleT;
use rivet_nn::StatefulModule;

#[pyclass(name = "Dropout", module = "rivet.nn")]
pub(super) struct PyDropout(pub(super) rivet_nn::Dropout);

#[pymethods]
impl PyDropout {
    #[new]
    fn new(p: f64) -> PyResult<Self> {
        rivet_nn::Dropout::new(p).map(Self).map_err(to_py_err)
    }

    fn forward_t(&self, input: &PyTensor, training: bool, key: &PyRandomKey) -> PyResult<PyTensor> {
        self.0
            .forward_t(&input.inner, training, key.0)
            .map(Into::into)
            .map_err(to_py_err)
    }

    fn forward(&self, input: &PyTensor, key: &PyRandomKey) -> PyResult<PyTensor> {
        self.0
            .forward(&input.inner, key.0)
            .map(Into::into)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (input, training=None, key=None))]
    fn __call__(
        &self,
        input: &PyTensor,
        training: Option<bool>,
        key: Option<&PyRandomKey>,
    ) -> PyResult<PyTensor> {
        let key = key.ok_or_else(|| PyTypeError::new_err("Dropout requires a RandomKey"))?;
        match training {
            Some(training) => self.forward_t(input, training, key),
            None => self.forward(input, key),
        }
    }
}

super::state::bind_state!(PyDropout);
