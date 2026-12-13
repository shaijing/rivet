use pyo3::prelude::*;

use super::container::PySequential;
use crate::{
    error::to_py_err,
    random::PyRandomKey,
    tensor::{device_from_name, dtype_from_name},
};

/// Construct a ResNet-18 classifier for NCHW RGB images.
#[pyfunction]
#[pyo3(signature = (classes, key, *, dtype="float32", device="cpu"))]
pub(super) fn resnet18(
    classes: usize,
    key: &PyRandomKey,
    dtype: &str,
    device: &str,
) -> PyResult<PySequential> {
    rivet_nn::resnet18(
        classes,
        dtype_from_name(dtype)?,
        &device_from_name(device)?,
        key.0,
    )
    .map(PySequential)
    .map_err(to_py_err)
}
