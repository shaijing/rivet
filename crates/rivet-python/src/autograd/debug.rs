use super::{PyTensor, callback_error, core_error};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError},
    prelude::*,
};
use rivet_core::autograd::{AnomalyGuard, AnomalyOptions, HookHandle};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHookHandle>()?;
    m.add_function(wrap_pyfunction!(detect_anomaly, m)?)
}

#[pyclass(name = "HookHandle", module = "rivet.autograd", frozen)]
struct PyHookHandle(HookHandle);
#[pymethods]
impl PyHookHandle {
    fn remove(&self) -> PyResult<bool> {
        self.0.remove().map_err(core_error)
    }
}

#[pymethods]
impl PyTensor {
    fn register_hook(&self, hook: &Bound<'_, PyAny>) -> PyResult<PyHookHandle> {
        if !hook.is_callable() {
            return Err(PyTypeError::new_err("register_hook expects a callable"));
        }
        let function = hook.clone().unbind();
        self.inner
            .register_hook(move |gradient| {
                Python::attach(|py| -> PyResult<_> {
                    let result = function
                        .bind(py)
                        .call1((PyTensor::from(gradient.clone()),))?;
                    if result.is_none() {
                        return Ok(None);
                    }
                    Ok(Some(result.cast::<PyTensor>()?.get().inner.clone()))
                })
                .map_err(callback_error)
            })
            .map(PyHookHandle)
            .map_err(core_error)
    }

    fn retain_grad(&self) -> PyResult<()> {
        self.inner.retain_grad().map_err(core_error)
    }
}

fn caller() -> Option<String> {
    Python::attach(|py| {
        let frame = py.import("sys").ok()?.call_method0("_getframe").ok()?;
        let code = frame.getattr("f_code").ok()?;
        let path = code.getattr("co_filename").ok()?.extract::<String>().ok()?;
        let line = frame.getattr("f_lineno").ok()?.extract::<usize>().ok()?;
        let function = code.getattr("co_name").ok()?.extract::<String>().ok()?;
        Some(format!("{path}:{line} in {function}"))
    })
}

#[pyclass(name = "_AnomalyScope", module = "rivet.autograd", unsendable)]
struct Scope {
    options: AnomalyOptions,
    guards: Vec<AnomalyGuard>,
}
#[pymethods]
impl Scope {
    fn __enter__(&mut self) {
        self.guards
            .push(AnomalyGuard::with_location(self.options, Some(caller)));
    }
    fn __exit__(
        &mut self,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let _guard = self
            .guards
            .pop()
            .ok_or_else(|| PyRuntimeError::new_err("detect_anomaly was not entered"))?;
        Ok(())
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        while self.guards.pop().is_some() {}
    }
}

#[pyfunction(signature=(*,check_nan=true,check_inf=true))]
fn detect_anomaly(check_nan: bool, check_inf: bool) -> Scope {
    Scope {
        options: AnomalyOptions {
            check_nan,
            check_inf,
        },
        guards: Vec::new(),
    }
}
