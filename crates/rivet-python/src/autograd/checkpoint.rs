//! Python callbacks retain their own callable until the last graph handle
//! is released. Replay and random-state management happen in Rust.
use super::callback_error;
use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};
use rivet_core::{
    Tensor,
    autograd::{self, CheckpointPolicy, CheckpointStage},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(checkpoint_sequential, m)?)
}

fn callback(
    f: &Bound<'_, PyAny>,
) -> PyResult<impl Fn(&Tensor) -> rivet_core::Result<Tensor> + Send + Sync + 'static> {
    if !f.is_callable() {
        return Err(PyTypeError::new_err("checkpoint expects a callable"));
    }
    let function = f.clone().unbind();
    Ok(move |x: &Tensor| {
        Python::attach(|py| -> PyResult<Tensor> {
            let y = function.bind(py).call1((PyTensor::from(x.clone()),))?;
            Ok(y.cast::<PyTensor>()?.get().inner.clone())
        })
        .map_err(callback_error)
    })
}

fn error(e: rivet_core::Error) -> PyErr {
    match e {
        rivet_core::Error::InvalidArgument { .. } => PyValueError::new_err(e.to_string()),
        _ => to_py_err(e),
    }
}

/// Save x and recompute f(x) once per reverse traversal.
#[pyfunction]
fn checkpoint(py: Python<'_>, f: &Bound<'_, PyAny>, x: &PyTensor) -> PyResult<PyTensor> {
    let run = callback(f)?;
    py.detach(|| autograd::checkpoint(run, &x.inner))
        .map(PyTensor::from)
        .map_err(error)
}

/// Apply unary stages with 'save', 'fixed' or 'cost' activation policies.
#[pyfunction]
#[pyo3(signature=(functions,x,*,policy="fixed",segment_size=1,costs=None,budget=1))]
fn checkpoint_sequential(
    py: Python<'_>,
    functions: &Bound<'_, PyAny>,
    x: &PyTensor,
    policy: &str,
    segment_size: usize,
    costs: Option<Vec<usize>>,
    budget: usize,
) -> PyResult<PyTensor> {
    let strategy = match policy {
        "save" => CheckpointPolicy::Save,
        "fixed" => CheckpointPolicy::Fixed(segment_size),
        "cost" => CheckpointPolicy::Cost(budget),
        _ => {
            return Err(PyValueError::new_err(
                "policy must be 'save', 'fixed' or 'cost'",
            ));
        }
    };
    let stages = functions
        .try_iter()?
        .enumerate()
        .map(|(i, item)| {
            let cost = costs.as_ref().and_then(|v| v.get(i)).copied().unwrap_or(1);
            Ok(CheckpointStage::new(callback(&item?)?, cost))
        })
        .collect::<PyResult<Vec<_>>>()?;
    if costs.is_some_and(|values| values.len() != stages.len()) {
        return Err(PyValueError::new_err("expected one cost per stage"));
    }
    py.detach(|| autograd::checkpoint_sequential(&stages, &x.inner, strategy))
        .map(PyTensor::from)
        .map_err(error)
}
