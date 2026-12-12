//! Snapshot state while using Rust, release locks before Python callbacks.
use super::callback_error;
use crate::{error::to_py_err as core_error, tensor::PyTensor};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use rivet_core::{
    Error, Tensor,
    autograd::{LossScaleState, LossScaler},
};
use std::sync::{
    Mutex, MutexGuard,
    atomic::{AtomicBool, Ordering},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLossScaler>()
}

fn error(e: Error) -> PyErr {
    match e {
        e @ Error::InvalidArgument { .. } => PyValueError::new_err(e.to_string()),
        e => core_error(e),
    }
}

fn parse_gradients(values: &Bound<'_, PyAny>) -> PyResult<Vec<Tensor>> {
    if let Ok(t) = values.cast::<PyTensor>() {
        return Ok(vec![t.get().inner.clone()]);
    }
    values
        .try_iter()?
        .map(|v| Ok(v?.cast::<PyTensor>()?.get().inner.clone()))
        .collect()
}

fn parse_state(state: &Bound<'_, PyDict>) -> PyResult<LossScaleState> {
    if state.len() != 6 {
        return Err(PyValueError::new_err(
            "expected six LossScaler state fields",
        ));
    }
    let field = |name: &str| {
        state
            .get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("missing LossScaler state field {name}")))
    };
    Ok(LossScaleState {
        scale: field("scale")?.extract()?,
        dynamic: field("dynamic")?.extract()?,
        growth_factor: field("growth_factor")?.extract()?,
        backoff_factor: field("backoff_factor")?.extract()?,
        growth_interval: field("growth_interval")?.extract()?,
        growth_tracker: field("growth_tracker")?.extract()?,
    })
}

/// Fixed or dynamic loss scaling for F32 or F64 losses and gradients.
#[pyclass(name = "LossScaler", module = "rivet.autograd", frozen)]
struct PyLossScaler {
    scaler: Mutex<LossScaler>,
    updating: AtomicBool,
}

impl From<LossScaler> for PyLossScaler {
    fn from(value: LossScaler) -> Self {
        Self {
            scaler: Mutex::new(value),
            updating: AtomicBool::new(false),
        }
    }
}

impl PyLossScaler {
    fn lock(&self) -> PyResult<MutexGuard<'_, LossScaler>> {
        self.scaler
            .lock()
            .map_err(|_| PyRuntimeError::new_err("loss scaler lock poisoned"))
    }

    // Reentrant reads see the last completed state. Concurrent or reentrant
    // updates fail explicitly rather than deadlocking a callback.
    fn begin_update(&self) -> PyResult<impl Drop + '_> {
        self.updating
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| PyRuntimeError::new_err("loss scaler update already in progress"))?;
        Ok(std::mem::DropGuard::new(&self.updating, |flag| {
            flag.store(false, Ordering::Release)
        }))
    }
}

#[pymethods]
impl PyLossScaler {
    #[new]
    #[pyo3(signature=(initial_scale=65536.,*,dynamic=true,growth_factor=2.,backoff_factor=0.5,growth_interval=2000))]
    fn new(
        initial_scale: f64,
        dynamic: bool,
        growth_factor: f64,
        backoff_factor: f64,
        growth_interval: usize,
    ) -> PyResult<Self> {
        LossScaler::from_state(LossScaleState {
            scale: initial_scale,
            dynamic,
            growth_factor,
            backoff_factor,
            growth_interval,
            growth_tracker: 0,
        })
        .map(Self::from)
        .map_err(error)
    }

    #[staticmethod]
    fn fixed(scale: f64) -> PyResult<Self> {
        LossScaler::fixed(scale).map(Self::from).map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature=(initial_scale=65536.,*,growth_factor=2.,backoff_factor=0.5,growth_interval=2000))]
    fn dynamic(
        initial_scale: f64,
        growth_factor: f64,
        backoff_factor: f64,
        growth_interval: usize,
    ) -> PyResult<Self> {
        LossScaler::dynamic(
            initial_scale,
            growth_factor,
            backoff_factor,
            growth_interval,
        )
        .map(Self::from)
        .map_err(error)
    }

    fn get_scale(&self) -> PyResult<f64> {
        Ok(self.lock()?.get_scale())
    }

    fn scale(&self, py: Python<'_>, loss: &PyTensor) -> PyResult<PyTensor> {
        let scaler = *self.lock()?;
        py.detach(|| scaler.scale(&loss.inner))
            .map(PyTensor::from)
            .map_err(error)
    }

    fn unscale(&self, py: Python<'_>, gradient: &PyTensor) -> PyResult<PyTensor> {
        let scaler = *self.lock()?;
        py.detach(|| scaler.unscale(&gradient.inner))
            .map(PyTensor::from)
            .map_err(error)
    }

    #[staticmethod]
    fn all_finite(py: Python<'_>, gradients: &Bound<'_, PyAny>) -> PyResult<bool> {
        let gradients = parse_gradients(gradients)?;
        py.detach(|| LossScaler::all_finite(&gradients))
            .map_err(error)
    }

    /// Call update(tuple_of_unscaled_gradients) only on a finite step.
    /// Returns whether the update ran. Leaf slots remain unchanged.
    fn step(
        &self,
        py: Python<'_>,
        gradients: &Bound<'_, PyAny>,
        update: Py<PyAny>,
    ) -> PyResult<bool> {
        if !update.bind(py).is_callable() {
            return Err(PyTypeError::new_err("expected a callable update"));
        }
        let scaled = parse_gradients(gradients)?;
        let _guard = self.begin_update()?;
        let mut candidate = *self.lock()?;
        let applied = py
            .detach(|| {
                candidate.step(&scaled, |values| {
                    Python::attach(|py| -> PyResult<()> {
                        let args = PyTuple::new(py, values.iter().cloned().map(PyTensor::from))?;
                        update.bind(py).call1((args,))?;
                        Ok(())
                    })
                    .map_err(callback_error)
                })
            })
            .map_err(error)?;
        *self.lock()? = candidate;
        Ok(applied)
    }

    fn state_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.lock()?.state();
        let dict = PyDict::new(py);
        dict.set_item("scale", state.scale)?;
        dict.set_item("dynamic", state.dynamic)?;
        dict.set_item("growth_factor", state.growth_factor)?;
        dict.set_item("backoff_factor", state.backoff_factor)?;
        dict.set_item("growth_interval", state.growth_interval)?;
        dict.set_item("growth_tracker", state.growth_tracker)?;
        Ok(dict)
    }

    #[staticmethod]
    fn from_state_dict(state: &Bound<'_, PyDict>) -> PyResult<Self> {
        LossScaler::from_state(parse_state(state)?)
            .map(Self::from)
            .map_err(error)
    }

    fn load_state_dict(&self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let state = parse_state(state)?;
        let _guard = self.begin_update()?;
        let mut candidate = *self.lock()?;
        candidate.load_state(state).map_err(error)?;
        *self.lock()? = candidate;
        Ok(())
    }
}
