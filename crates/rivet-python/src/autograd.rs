mod aux;
use aux::Aux;
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use rivet_core::autograd::{
    Argnums, AutogradError as CoreAutogradError, GradModeGuard, Pullback, TransformError, try_vjp,
};

use crate::{error::to_py_err as core_error, tensor::PyTensor};

pyo3::create_exception!(
    rivet.autograd,
    AutogradError,
    PyRuntimeError,
    "Differentiation failure with kind, op, dtype and reason attributes."
);

pub(crate) fn to_py_err(err: CoreAutogradError) -> PyErr {
    let error = AutogradError::new_err(err.to_string());
    Python::attach(|py| {
        let value = error.value(py);
        value.setattr("kind", err.kind.name())?;
        value.setattr("op", err.op)?;
        value.setattr("dtype", err.dtype.name())?;
        value.setattr("reason", err.reason.as_ref())
    })
    .err()
    .unwrap_or(error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("AutogradError", m.py().get_type::<AutogradError>())?;
    m.add_class::<PyPullback>()?;
    m.add_class::<PyArgnums>()?;
    m.add_function(wrap_pyfunction!(vjp, m)?)?;
    m.add_function(wrap_pyfunction!(is_grad_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(no_grad, m)?)?;
    m.add_function(wrap_pyfunction!(enable_grad, m)?)?;
    Ok(())
}

/// A reusable vector-Jacobian product that holds only the Rust graph.
#[pyclass(name = "Pullback", module = "rivet.autograd", frozen)]
struct PyPullback {
    inner: Pullback,
}

#[pymethods]
impl PyPullback {
    /// Apply the transpose of the Jacobian to an output-shaped seed.
    fn __call__(&self, py: Python<'_>, seed: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.inner.apply(&seed.inner))
            .map(PyTensor::from)
            .map_err(core_error)
    }

    /// Apply the scalar seed one. Requires a rank-zero output.
    fn apply_scalar(&self, py: Python<'_>) -> PyResult<PyTensor> {
        py.detach(|| self.inner.apply_scalar())
            .map(PyTensor::from)
            .map_err(core_error)
    }
}

/// Run f(x) once and return its detached value and a reusable pullback.
#[pyfunction]
fn vjp(f: &Bound<'_, PyAny>, x: &PyTensor) -> PyResult<(PyTensor, PyPullback)> {
    let (value, inner) = try_vjp(
        |input| -> PyResult<_> {
            let output = f.call1((PyTensor::from(input.clone()),))?;
            Ok(output.cast::<PyTensor>()?.get().inner.clone())
        },
        &x.inner,
    )
    .map_err(|err| match err {
        TransformError::Core(err) => core_error(err),
        TransformError::Callback(err) => err,
    })?;
    Ok((value.into(), PyPullback { inner }))
}

fn selection_error(error: rivet_core::Error) -> PyErr {
    match error {
        rivet_core::Error::InvalidArgument { op: "argnums", .. } => {
            PyValueError::new_err(error.to_string())
        }
        other => core_error(other),
    }
}

// Keep selection validation and the entire reverse pass in core. Opaque
// positional arguments and keyword options pass through to the callback.
#[pyclass(name = "_Argnums", module = "rivet._rivet", frozen)]
struct PyArgnums(Argnums);

#[pymethods]
impl PyArgnums {
    #[new]
    fn new(indices: Vec<usize>) -> PyResult<Self> {
        Argnums::new(indices).map(Self).map_err(selection_error)
    }

    fn evaluate(
        &self,
        py: Python<'_>,
        f: Py<PyAny>,
        args: Py<PyTuple>,
        kwargs: Py<PyDict>,
        has_aux: bool,
    ) -> PyResult<(PyTensor, Vec<PyTensor>, Option<Py<PyAny>>)> {
        let inputs = args
            .bind(py)
            .iter()
            .map(|item| item.cast::<PyTensor>().ok().map(|t| t.get().inner.clone()))
            .collect();
        let ((value, aux), gradients) = py
            .detach(|| {
                self.0.try_value_and_grad_with_aux(inputs, |temporary| {
                    Python::attach(|py| -> PyResult<_> {
                        let args = args.bind(py);
                        let values = temporary
                            .iter()
                            .enumerate()
                            .map(|(i, value)| match value {
                                Some(tensor) => {
                                    Ok(Py::new(py, PyTensor::from(tensor.clone()))?.into_any())
                                }
                                None => Ok(args.get_item(i)?.unbind()),
                            })
                            .collect::<PyResult<Vec<_>>>()?;
                        let output = f
                            .bind(py)
                            .call(PyTuple::new(py, values)?, Some(kwargs.bind(py)))?;
                        if !has_aux {
                            return Ok((output.cast::<PyTensor>()?.get().inner.clone(), None));
                        }
                        let pair = output
                            .cast_exact::<PyTuple>()
                            .ok()
                            .filter(|v| v.len() == 2)
                            .ok_or_else(|| {
                                PyTypeError::new_err("has_aux=True requires a (loss, aux) pair")
                            })?;
                        let loss = pair.get_item(0)?.cast::<PyTensor>()?.get().inner.clone();
                        let aux = Aux::parse(&pair.get_item(1)?, &mut Vec::new())?;
                        Ok((loss, Some(aux)))
                    })
                })
            })
            .map_err(|err| match err {
                TransformError::Core(e) => selection_error(e),
                TransformError::Callback(e) => e,
            })?;
        Ok((
            value.into(),
            gradients.into_iter().map(PyTensor::from).collect(),
            aux.map(|v| v.into_python(py)).transpose()?,
        ))
    }
}

/// Return the recording mode of this thread.
#[pyfunction]
fn is_grad_enabled() -> bool {
    rivet_core::autograd::is_grad_enabled()
}

/// Disable graph recording inside a with block on the current thread.
#[pyfunction]
fn no_grad() -> PyGradMode {
    PyGradMode::new(false)
}

/// Enable graph recording, including within a no_grad block.
#[pyfunction]
fn enable_grad() -> PyGradMode {
    PyGradMode::new(true)
}

// Guards restore Rust thread-local state and must be dropped on the entering
// thread. Defer installation to __enter__ so creating a context has no effect.
#[pyclass(name = "_GradMode", module = "rivet.autograd", unsendable)]
struct PyGradMode {
    enabled: bool,
    guards: Vec<GradModeGuard>,
}

impl PyGradMode {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            guards: Vec::new(),
        }
    }
}

#[pymethods]
impl PyGradMode {
    fn __enter__(&mut self) {
        self.guards.push(GradModeGuard::new(self.enabled));
    }

    fn __exit__(
        &mut self,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let _guard = self
            .guards
            .pop()
            .ok_or_else(|| PyRuntimeError::new_err("gradient context was never entered"))?;
        Ok(())
    }
}

impl Drop for PyGradMode {
    fn drop(&mut self) {
        // Preserve LIFO restoration if manually entered without __exit__.
        while self.guards.pop().is_some() {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rivet_core::{DType, Error, autograd::AutogradErrorKind};

    #[test]
    fn autograd_diagnostics_survive_the_shared_error_mapper() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let diagnostic = CoreAutogradError {
                kind: AutogradErrorKind::SeedMismatch,
                op: "backward",
                dtype: DType::F64,
                reason: "expected scalar seed, got shape [2]".into(),
            };
            let message = diagnostic.to_string();
            let error = crate::error::to_py_err(Error::Autograd(diagnostic));
            assert!(error.is_instance_of::<AutogradError>(py));
            let value = error.value(py);
            assert_eq!(value.str()?.to_str()?, message);
            for (name, expected) in [
                ("kind", "SeedMismatch"),
                ("op", "backward"),
                ("dtype", "float64"),
                ("reason", "expected scalar seed, got shape [2]"),
            ] {
                assert_eq!(value.getattr(name)?.extract::<String>()?, expected);
            }
            Ok(())
        })
    }
}
