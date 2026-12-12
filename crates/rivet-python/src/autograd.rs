use pyo3::{exceptions::PyRuntimeError, prelude::*};
use rivet_core::autograd::AutogradError as CoreAutogradError;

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
