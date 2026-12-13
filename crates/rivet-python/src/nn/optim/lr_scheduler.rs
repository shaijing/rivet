use pyo3::prelude::*;
use rivet_nn::optim::{LrScheduler, Schedule};

use crate::error::to_py_err;

use super::sgd::PySgd;

#[pyclass(name = "Schedule", module = "rivet.nn.optim", frozen)]
pub(super) struct PySchedule(Schedule);

#[pymethods]
impl PySchedule {
    #[staticmethod]
    #[pyo3(signature = (step_size, gamma=0.1))]
    fn step(step_size: u64, gamma: f64) -> Self {
        Self(Schedule::Step { step_size, gamma })
    }

    #[staticmethod]
    #[pyo3(signature = (milestones, gamma=0.1))]
    fn multi_step(milestones: Vec<u64>, gamma: f64) -> Self {
        Self(Schedule::MultiStep { milestones, gamma })
    }

    #[staticmethod]
    fn exponential(gamma: f64) -> Self {
        Self(Schedule::Exponential { gamma })
    }

    #[staticmethod]
    fn linear(start_factor: f64, end_factor: f64, steps: u64) -> Self {
        Self(Schedule::Linear {
            start_factor,
            end_factor,
            steps,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (steps, min_lr=0.0))]
    fn cosine_annealing(steps: u64, min_lr: f64) -> Self {
        Self(Schedule::CosineAnnealing { steps, min_lr })
    }
}

#[pyclass(name = "LrScheduler", module = "rivet.nn.optim")]
pub(super) struct PyLrScheduler(LrScheduler);

#[pymethods]
impl PyLrScheduler {
    #[new]
    fn new(optimizer: &mut PySgd, schedule: &PySchedule) -> PyResult<Self> {
        LrScheduler::new(&mut optimizer.0, schedule.0.clone())
            .map(Self)
            .map_err(to_py_err)
    }

    #[getter]
    fn step_index(&self) -> u64 {
        self.0.step_index()
    }

    #[getter]
    fn last_lr(&self) -> f64 {
        self.0.last_lr()
    }

    fn step(&mut self, optimizer: &mut PySgd) -> PyResult<f64> {
        self.0.step(&mut optimizer.0).map_err(to_py_err)
    }

    fn set_step(&mut self, optimizer: &mut PySgd, step: u64) -> PyResult<f64> {
        self.0.set_step(&mut optimizer.0, step).map_err(to_py_err)
    }

    fn apply(&self, optimizer: &mut PySgd) -> PyResult<()> {
        self.0.apply(&mut optimizer.0).map_err(to_py_err)
    }
}
