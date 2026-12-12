//! Thin adapters for existing-graph queries. Python shares one collection
//! between callers, while the core API requires exclusive access to mutate it.
use crate::{error::to_py_err as core_error, tensor::PyTensor};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rivet_core::{
    Error, Tensor,
    autograd::{self, GradOptions, Gradients, UnusedGrad},
};
use std::sync::{Mutex, MutexGuard};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGradients>()?;
    m.add_function(wrap_pyfunction!(gradients, m)?)?;
    m.add_function(wrap_pyfunction!(backward_many, m)?)?;
    Ok(())
}

/// Independent gradients keyed by logical Tensor identity.
#[pyclass(name = "Gradients", module = "rivet.autograd", frozen)]
pub(crate) struct PyGradients(Mutex<Gradients>);

impl From<Gradients> for PyGradients {
    fn from(values: Gradients) -> Self {
        Self(Mutex::new(values))
    }
}

impl PyGradients {
    fn lock(&self) -> PyResult<MutexGuard<'_, Gradients>> {
        self.0
            .lock()
            .map_err(|_| PyRuntimeError::new_err("gradient collection lock poisoned"))
    }
}

#[pymethods]
impl PyGradients {
    #[new]
    fn new() -> Self {
        Gradients::new().into()
    }

    /// Return an immutable gradient snapshot or None.
    fn get(&self, input: &PyTensor) -> PyResult<Option<PyTensor>> {
        Ok(self.lock()?.get(&input.inner).cloned().map(PyTensor::from))
    }

    /// Remove and return a gradient, or None if it was absent.
    fn remove(&self, input: &PyTensor) -> PyResult<Option<PyTensor>> {
        Ok(self.lock()?.remove(&input.inner).map(PyTensor::from))
    }

    /// Check the input identity even if other inputs share its storage.
    fn contains(&self, input: &PyTensor) -> PyResult<bool> {
        Ok(self.lock()?.contains(&input.inner))
    }

    fn __contains__(&self, input: &PyTensor) -> PyResult<bool> {
        self.contains(input)
    }

    /// Add a matching gradient. Existing snapshots remain valid.
    fn accumulate(&self, py: Python<'_>, input: &PyTensor, gradient: &PyTensor) -> PyResult<()> {
        // Drop the mutex guard before reacquiring Python to construct errors.
        py.detach(|| {
            self.lock()
                .map(|mut values| values.accumulate(&input.inner, gradient.inner.clone()))
        })?
        .map_err(core_error)
    }

    /// Release all stored values.
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.lock().map(|mut values| values.clear()))
    }

    fn len(&self) -> PyResult<usize> {
        Ok(self.lock()?.len())
    }

    fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    fn is_empty(&self) -> PyResult<bool> {
        Ok(self.lock()?.is_empty())
    }
}

fn tensor(item: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    Ok(item.cast::<PyTensor>()?.get().inner.clone())
}

fn one_or_many<T>(
    value: &Bound<'_, PyAny>,
    parse: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    if value.is_instance_of::<PyTensor>() {
        return Ok(vec![parse(value)?]);
    }
    value.try_iter()?.map(|item| parse(&item?)).collect()
}

fn parse_seeds(value: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Option<Tensor>>> {
    match value {
        None => Ok(Vec::new()),
        Some(value) => one_or_many(value, |item| {
            (!item.is_none()).then(|| tensor(item)).transpose()
        }),
    }
}

fn query_error(error: Error) -> PyErr {
    match error {
        Error::InvalidArgument { .. } => PyValueError::new_err(error.to_string()),
        other => core_error(other),
    }
}

/// Query an existing graph in input order without updating leaf slots.
/// Accept one Tensor or a sequence for each of outputs, inputs and seeds.
/// With create_graph=True, preserve dependencies on primals and seeds.
/// The unused policy is 'error', 'none' or 'zero'.
#[pyfunction]
#[pyo3(signature = (outputs, inputs, seeds=None, *, unused="error", create_graph=false))]
fn gradients<'py>(
    py: Python<'py>,
    outputs: &Bound<'py, PyAny>,
    inputs: &Bound<'py, PyAny>,
    seeds: Option<&Bound<'py, PyAny>>,
    unused: &str,
    create_graph: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let unused = match unused {
        "error" => UnusedGrad::Error,
        "none" => UnusedGrad::None,
        "zero" => UnusedGrad::Zero,
        _ => {
            return Err(PyValueError::new_err(
                "unused must be 'error', 'none' or 'zero'",
            ));
        }
    };
    let outputs = one_or_many(outputs, tensor)?;
    let inputs = one_or_many(inputs, tensor)?;
    let seeds = parse_seeds(seeds)?;
    let query = if create_graph {
        autograd::gradients_with_graph
    } else {
        autograd::gradients
    };
    let result = py
        .detach(|| query(&outputs, &inputs, &seeds, GradOptions { unused }))
        .map_err(query_error)?;
    PyTuple::new(py, result.into_iter().map(|v| v.map(PyTensor::from)))
}

/// Accumulate the sum of the output pullbacks in one reverse traversal.
#[pyfunction]
#[pyo3(signature = (outputs, seeds=None,*,retain_graph=false))]
fn backward_many(
    py: Python<'_>,
    outputs: &Bound<'_, PyAny>,
    seeds: Option<&Bound<'_, PyAny>>,
    retain_graph: bool,
) -> PyResult<()> {
    let outputs = one_or_many(outputs, tensor)?;
    let seeds = parse_seeds(seeds)?;
    py.detach(|| {
        if retain_graph {
            autograd::backward_many_retain(&outputs, &seeds)
        } else {
            autograd::backward_many(&outputs, &seeds)
        }
    })
    .map_err(query_error)
}
