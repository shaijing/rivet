//! Python adapters for bounded eager loops. Core owns iteration, shape
//! validation and the differentiation boundary around the predicate.
use super::callback_error;
use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyInt},
};
use rivet_core::{
    Error, Tensor,
    autograd::{self, LoopBound},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_dynamic_fori_loop, m)?)?;
    m.add_function(wrap_pyfunction!(while_loop, m)?)
}

fn failure(error: Error) -> PyErr {
    match error {
        Error::InvalidArgument { .. } | Error::InvalidRank { .. } => {
            PyValueError::new_err(error.to_string())
        }
        other => to_py_err(other),
    }
}

fn bound(value: &Bound<'_, PyAny>) -> PyResult<LoopBound> {
    if let Ok(t) = value.cast::<PyTensor>() {
        Ok(LoopBound::from(&t.get().inner))
    } else {
        value
            .cast_exact::<PyInt>()?
            .extract::<i64>()
            .map(LoopBound::Index)
    }
}

fn limit(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    value
        .cast_exact::<PyInt>()?
        .extract::<usize>()
        .map_err(|_| PyValueError::new_err("max_steps must be a nonnegative index"))
}

fn tensor(value: Bound<'_, PyAny>) -> PyResult<Tensor> {
    Ok(value.cast::<PyTensor>()?.get().inner.clone())
}

#[pyfunction]
#[pyo3(signature=(lower,upper,body_fun,init_val,*,max_steps))]
fn _dynamic_fori_loop(
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    body_fun: &Bound<'_, PyAny>,
    init_val: &PyTensor,
    max_steps: &Bound<'_, PyAny>,
) -> PyResult<PyTensor> {
    if !body_fun.is_callable() {
        return Err(PyTypeError::new_err("fori_loop expects a callable"));
    }
    let body = |i, t: &Tensor| {
        body_fun
            .call1((i, PyTensor::from(t.clone())))
            .and_then(tensor)
            .map_err(callback_error)
    };
    autograd::dynamic_fori_loop(
        bound(lower)?,
        bound(upper)?,
        body,
        &init_val.inner,
        limit(max_steps)?,
    )
    .map(PyTensor::from)
    .map_err(failure)
}

/// Evaluate cond_fun on a detached carry. Differentiate the executed body
/// operations in either direction. A true condition after max_steps updates
/// raises ValueError without returning a partial result.
#[pyfunction]
#[pyo3(signature=(cond_fun,body_fun,init_val,*,max_steps))]
fn while_loop(
    cond_fun: &Bound<'_, PyAny>,
    body_fun: &Bound<'_, PyAny>,
    init_val: &PyTensor,
    max_steps: &Bound<'_, PyAny>,
) -> PyResult<PyTensor> {
    if !cond_fun.is_callable() || !body_fun.is_callable() {
        return Err(PyTypeError::new_err(
            "while_loop expects callable condition and body",
        ));
    }
    let cond = |t: &Tensor| {
        let result = cond_fun
            .call1((PyTensor::from(t.clone()),))
            .map_err(callback_error)?;
        if let Ok(value) = result.cast::<PyTensor>() {
            return value.get().inner.to_bool();
        }
        if !result.is_instance_of::<PyBool>() {
            return Err(callback_error(PyTypeError::new_err(
                "while_loop condition must return a bool or scalar Tensor",
            )));
        }
        result.extract::<bool>().map_err(callback_error)
    };
    let body = |t: &Tensor| {
        body_fun
            .call1((PyTensor::from(t.clone()),))
            .and_then(tensor)
            .map_err(callback_error)
    };
    autograd::while_loop(
        cond,
        body,
        &init_val.inner,
        if max_steps.is_none() {
            None
        } else {
            Some(limit(max_steps)?)
        },
    )
    .map(PyTensor::from)
    .map_err(failure)
}
