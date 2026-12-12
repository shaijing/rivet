use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use rivet_core::autograd::{ParallelGuard, ParallelOptions};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parallel_backward, m)?)
}

#[pyclass(name = "_ParallelScope", module = "rivet.autograd", unsendable)]
struct Scope {
    options: ParallelOptions,
    guards: Vec<ParallelGuard>,
}

#[pymethods]
impl Scope {
    fn __enter__(&mut self) -> PyResult<()> {
        let guard =
            ParallelGuard::new(self.options).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.guards.push(guard);
        Ok(())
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
            .ok_or_else(|| PyRuntimeError::new_err("parallel_backward was not entered"))?;
        Ok(())
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        while self.guards.pop().is_some() {}
    }
}

/// Use a dedicated graph worker pool until leaving the context.
#[pyfunction(signature=(workers=4,*,deterministic=true))]
fn parallel_backward(workers: isize, deterministic: bool) -> PyResult<Scope> {
    if workers <= 0 {
        return Err(PyValueError::new_err("workers must be positive"));
    }
    Ok(Scope {
        options: ParallelOptions {
            workers: workers as usize,
            deterministic,
        },
        guards: Vec::new(),
    })
}
