use crate::{
    error::to_py_err,
    random::PyRandomKey,
    tensor::{PyTensor, device_from_name, dtype_from_name},
};
use pyo3::prelude::*;
use rivet_nn::Module;
use rivet_nn::StatefulModule;

#[pyclass(name = "Linear", module = "rivet.nn")]
pub(super) struct PyLinear(pub(super) rivet_nn::Linear);

#[pymethods]
impl PyLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, key, *, bias=true, dtype="float32", device="cpu"))]
    fn new(
        in_features: usize,
        out_features: usize,
        key: &PyRandomKey,
        bias: bool,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        rivet_nn::Linear::new(
            in_features,
            out_features,
            bias,
            dtype_from_name(dtype)?,
            &device_from_name(device)?,
            key.0,
        )
        .map(Self)
        .map_err(to_py_err)
    }

    #[getter]
    fn weight(&self) -> PyTensor {
        self.0.weight.clone().into()
    }

    #[setter]
    fn set_weight(&mut self, weight: &PyTensor) {
        self.0.weight = weight.inner.clone();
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

super::state::bind_state!(PyLinear);
#[pyfunction]
#[pyo3(signature = (input, weight, bias=None))]
pub(super) fn linear(
    input: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    rivet_nn::linear(&input.inner, &weight.inner, bias.map(|b| &b.inner))
        .map(Into::into)
        .map_err(to_py_err)
}
