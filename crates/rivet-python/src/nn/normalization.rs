use crate::{
    error::to_py_err,
    tensor::{PyTensor, device_from_name, dtype_from_name},
};
use pyo3::prelude::*;
use rivet_nn::Module;
use rivet_nn::StatefulModule;

#[pyclass(name = "LayerNorm", module = "rivet.nn")]
pub(super) struct PyLayerNorm(pub(super) rivet_nn::LayerNorm);

#[pymethods]
impl PyLayerNorm {
    #[new]
    #[pyo3(signature = (normalized_shape, *, eps=1e-5, affine=true, dtype="float32", device="cpu"))]
    fn new(
        normalized_shape: Vec<usize>,
        eps: f64,
        affine: bool,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        rivet_nn::LayerNorm::new(
            normalized_shape,
            eps,
            affine,
            dtype_from_name(dtype)?,
            &device_from_name(device)?,
        )
        .map(Self)
        .map_err(to_py_err)
    }

    #[getter]
    fn weight(&self) -> Option<PyTensor> {
        self.0.weight.clone().map(Into::into)
    }

    #[setter]
    fn set_weight(&mut self, weight: Option<&PyTensor>) {
        self.0.weight = weight.map(|w| w.inner.clone());
    }

    #[getter]
    fn bias(&self) -> Option<PyTensor> {
        self.0.bias.clone().map(Into::into)
    }

    #[setter]
    fn set_bias(&mut self, bias: Option<&PyTensor>) {
        self.0.bias = bias.map(|b| b.inner.clone());
    }

    fn forward(&self, input: &PyTensor) -> PyResult<PyTensor> {
        self.0
            .forward(&input.inner)
            .map(Into::into)
            .map_err(to_py_err)
    }

    fn __call__(&self, input: &PyTensor) -> PyResult<PyTensor> {
        self.forward(input)
    }
}

super::state::bind_state!(PyLayerNorm);
