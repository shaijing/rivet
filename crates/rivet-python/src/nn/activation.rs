use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::prelude::*;
use rivet_nn::Module;

#[pyclass(name = "Activation", module = "rivet.nn", eq, eq_int)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum PyActivation {
    Relu,
    Gelu,
    Silu,
    Tanh,
    Sigmoid,
}

impl PyActivation {
    pub(super) fn native(&self) -> rivet_nn::Activation {
        match self {
            Self::Relu => rivet_nn::Activation::Relu,
            Self::Gelu => rivet_nn::Activation::Gelu,
            Self::Silu => rivet_nn::Activation::Silu,
            Self::Tanh => rivet_nn::Activation::Tanh,
            Self::Sigmoid => rivet_nn::Activation::Sigmoid,
        }
    }
}

#[pymethods]
impl PyActivation {
    fn forward(&self, input: &PyTensor) -> PyResult<PyTensor> {
        self.native()
            .forward(&input.inner)
            .map(Into::into)
            .map_err(to_py_err)
    }

    fn __call__(&self, input: &PyTensor) -> PyResult<PyTensor> {
        self.forward(input)
    }
}
