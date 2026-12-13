use pyo3::prelude::*;
use rivet_nn::{Module, StatefulModule};

use super::state::bind_state;
use crate::{error::to_py_err, tensor::PyTensor};

#[pyclass(name = "Flatten", module = "rivet.nn")]
pub(super) struct PyFlatten(pub(super) rivet_nn::Flatten);

#[pymethods]
impl PyFlatten {
    #[new]
    #[pyo3(signature = (start_dim=1, end_dim=-1))]
    fn new(start_dim: isize, end_dim: isize) -> Self {
        Self(rivet_nn::Flatten::new(start_dim, end_dim))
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

bind_state!(PyFlatten);
