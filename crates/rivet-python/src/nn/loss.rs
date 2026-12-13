use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{exceptions::PyValueError, prelude::*};
use rivet_nn::Reduction;

fn parse_reduction(reduction: &str) -> PyResult<Reduction> {
    match reduction {
        "none" => Ok(Reduction::None),
        "sum" => Ok(Reduction::Sum),
        "mean" => Ok(Reduction::Mean),
        _ => Err(PyValueError::new_err(
            "reduction must be 'none', 'sum', or 'mean'",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (input, target, reduction="mean"))]
pub(super) fn mse_loss(input: &PyTensor, target: &PyTensor, reduction: &str) -> PyResult<PyTensor> {
    rivet_nn::mse_loss(&input.inner, &target.inner, parse_reduction(reduction)?)
        .map(Into::into)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (logits, target, reduction="mean"))]
pub(super) fn cross_entropy(
    logits: &PyTensor,
    target: &PyTensor,
    reduction: &str,
) -> PyResult<PyTensor> {
    rivet_nn::cross_entropy(&logits.inner, &target.inner, parse_reduction(reduction)?)
        .map(Into::into)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (input, target, reduction="mean"))]
pub(super) fn l1_loss(input: &PyTensor, target: &PyTensor, reduction: &str) -> PyResult<PyTensor> {
    rivet_nn::l1_loss(&input.inner, &target.inner, parse_reduction(reduction)?)
        .map(Into::into)
        .map_err(to_py_err)
}
