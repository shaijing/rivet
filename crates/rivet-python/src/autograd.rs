mod auxiliary;
mod check;
mod checkpoint;
mod complex;
mod curvature;
mod custom;
mod debug;
pub(crate) mod gradients;
mod implicit;
mod inspection;
pub(crate) mod ir;
mod loops;
mod multi;
mod parallel;
mod precision;
mod scaler;
mod scientific;
mod scan;
mod transforms;
mod tree;
mod vmap;
use auxiliary::Aux;
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use rivet_core::autograd::{
    Argnums, AutogradError as CoreAutogradError, GradModeGuard, TransformError,
};

use crate::{error::to_py_err as core_error, tensor::PyTensor};

pyo3::create_exception!(
    rivet.autograd,
    AutogradError,
    PyRuntimeError,
    "Differentiation failure with kind, op, dtype and reason attributes."
);

pub(super) fn callback_error(error: PyErr) -> rivet_core::Error {
    rivet_core::Error::Callback(Box::new(error))
}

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
    custom::register(m)?;
    curvature::register(m)?;
    complex::register(m)?;
    debug::register(m)?;
    checkpoint::register(m)?;
    scaler::register(m)?;
    scientific::register(m)?;
    scan::register(m)?;
    implicit::register(m)?;
    loops::register(m)?;
    parallel::register(m)?;
    precision::register(m)?;
    check::register(m)?;
    gradients::register(m)?;
    multi::register(m)?;
    inspection::register(m)?;
    ir::register(m)?;
    tree::register_nodes(m)?;
    m.add_function(wrap_pyfunction!(_split_aux, m)?)?;
    m.add_function(wrap_pyfunction!(_empty_value_and_grad, m)?)?;
    transforms::register(m)?;
    vmap::register(m)?;
    m.add_class::<PyArgnums>()?;
    m.add_function(wrap_pyfunction!(is_grad_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(no_grad, m)?)?;
    m.add_function(wrap_pyfunction!(enable_grad, m)?)?;
    Ok(())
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

#[pyfunction]
fn _split_aux(result: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    use rivet_core::autograd::DetachAux;
    let pair = result
        .cast_exact::<PyTuple>()
        .ok()
        .filter(|p| p.len() == 2)
        .ok_or_else(|| PyTypeError::new_err("has_aux=True requires a (primary, aux) pair"))?;
    let aux = Aux::parse(&pair.get_item(1)?, &mut Vec::new())?;
    Ok((
        pair.get_item(0)?.unbind(),
        aux.detach_aux().into_python(result.py())?,
    ))
}

#[pyfunction]
fn _empty_value_and_grad(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    params: &Bound<'_, PyAny>,
    has_aux: bool,
) -> PyResult<(PyTensor, Py<PyAny>, Py<PyAny>)> {
    let mut inputs = Vec::new();
    let spec = tree::Tree::primal(params, &mut inputs)?;
    if !spec.empty_container() {
        return Err(PyValueError::new_err(
            "the selected parameters contain no Tensor leaves",
        ));
    }
    let mut aux = py.None();
    let (mut outputs, pull) = rivet_core::autograd::try_vjp_leaves(
        |_| -> PyResult<_> {
            let result = f.call1((params,))?;
            let primary = if has_aux {
                let (value, other) = _split_aux(&result)?;
                aux = other;
                value
            } else {
                result.unbind()
            };
            Ok(vec![
                primary.bind(py).cast::<PyTensor>()?.get().inner.clone(),
            ])
        },
        &inputs,
    )
    .map_err(|e| match e {
        TransformError::Core(e) => core_error(e),
        TransformError::Callback(e) => e,
    })?;
    let gradients = pull.apply_scalar().map_err(core_error)?;
    Ok((
        outputs.remove(0).into(),
        spec.derivatives(py, gradients)?,
        aux,
    ))
}

// Clone only the immutable execution handle. Never hold the mutex
// while validating Python objects or invoking callbacks.
struct Handle<T>(std::sync::Mutex<Option<std::sync::Arc<T>>>);
impl<T> Handle<T> {
    fn new(value: T) -> Self {
        Self(std::sync::Mutex::new(Some(std::sync::Arc::new(value))))
    }
    fn snapshot(&self) -> Option<std::sync::Arc<T>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    fn get(&self, consume: bool) -> PyResult<std::sync::Arc<T>> {
        let handle = if consume {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
        } else {
            self.snapshot()
        };
        handle.ok_or_else(|| {
            to_py_err(CoreAutogradError {
                kind: rivet_core::autograd::AutogradErrorKind::Consumed,
                op: "apply",
                dtype: rivet_core::DType::F64,
                reason: "derivative handle has already been consumed".into(),
            })
        })
    }
}
