//! Python owns the context manager; Rust selects operation and gradient dtypes.
use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use rivet_core::{
    DType,
    autograd::{self, AutocastGuard, MixedPrecision},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMixedPrecision>()?;
    m.add_function(wrap_pyfunction!(autocast, m)?)?;
    m.add_function(wrap_pyfunction!(current_autocast, m)?)
}

#[pyclass(name = "MixedPrecision", module = "rivet.autograd", frozen)]
struct PyMixedPrecision(MixedPrecision);

#[pymethods]
impl PyMixedPrecision {
    #[new]
    #[pyo3(signature=(dtype="bfloat16"))]
    fn new(dtype: &str) -> PyResult<Self> {
        let dtype = match dtype {
            "float16" => DType::F16,
            "bfloat16" => DType::BF16,
            _ => return Err(PyValueError::new_err("expected float16 or bfloat16")),
        };
        MixedPrecision::new(dtype).map(Self).map_err(to_py_err)
    }

    #[getter]
    fn compute_dtype(&self) -> &'static str {
        self.0.compute_dtype().name()
    }
    #[getter]
    fn output_dtype(&self) -> &'static str {
        self.0.output_dtype().name()
    }
    #[getter]
    fn reduction_dtype(&self) -> &'static str {
        self.0.reduction_dtype().name()
    }
    #[getter]
    fn gradient_dtype(&self) -> &'static str {
        self.0.gradient_dtype().name()
    }

    /// Widen half storage to float32 without creating a gradient slot.
    /// Float32 and float64 inputs retain any outer derivative history.
    fn promote_input(&self, py: Python<'_>, input: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.0.promote_input(&input.inner))
            .map(PyTensor::from)
            .map_err(to_py_err)
    }

    /// Start a full-precision training leaf with an independent gradient slot.
    fn master_parameter(&self, py: Python<'_>, input: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.0.master_parameter(&input.inner))
            .map(PyTensor::from)
            .map_err(to_py_err)
    }

    /// Return a detached low-precision snapshot.
    fn compute_copy(&self, py: Python<'_>, input: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.0.compute_copy(&input.inner))
            .map(PyTensor::from)
            .map_err(to_py_err)
    }
}

#[pyclass(name = "_Autocast", module = "rivet.autograd", unsendable)]
struct PyAutocast {
    policy: Option<MixedPrecision>,
    guards: Vec<AutocastGuard>,
}

#[pymethods]
impl PyAutocast {
    fn __enter__(&mut self) -> Option<PyMixedPrecision> {
        self.guards.push(AutocastGuard::new(self.policy));
        self.policy.map(PyMixedPrecision)
    }

    fn __exit__(
        &mut self,
        _ty: &Bound<'_, PyAny>,
        _error: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let _guard = self
            .guards
            .pop()
            .ok_or_else(|| PyRuntimeError::new_err("autocast was not entered"))?;
        Ok(())
    }
}

impl Drop for PyAutocast {
    fn drop(&mut self) {
        while self.guards.pop().is_some() {}
    }
}

/// Apply the CPU mixed precision policy in a thread-local context.
/// Selected float16/bfloat16 arguments to functional differentiation are
/// promoted to float32. Supply float32 directions for those arguments.
#[pyfunction]
#[pyo3(signature=(dtype="bfloat16", *, enabled=true))]
fn autocast(dtype: &str, enabled: bool) -> PyResult<PyAutocast> {
    let policy = PyMixedPrecision::new(dtype)?.0;
    Ok(PyAutocast {
        policy: enabled.then_some(policy),
        guards: Vec::new(),
    })
}

/// Return the current thread's policy or None when disabled.
#[pyfunction]
fn current_autocast() -> Option<PyMixedPrecision> {
    autograd::current_autocast().map(PyMixedPrecision)
}
