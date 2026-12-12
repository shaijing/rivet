use pyo3::{exceptions::PyRuntimeError, prelude::*};
use rivet_core::autograd::{AutogradError as CoreAutogradError, GradModeGuard};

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
    m.add_function(wrap_pyfunction!(is_grad_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(no_grad, m)?)?;
    m.add_function(wrap_pyfunction!(enable_grad, m)?)?;
    Ok(())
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
