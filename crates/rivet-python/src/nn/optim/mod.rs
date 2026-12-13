use pyo3::prelude::*;

mod lr_scheduler;
mod sgd;

pub(super) fn register(nn: &Bound<'_, PyModule>) -> PyResult<()> {
    let optim = PyModule::new(nn.py(), "_optim")?;
    optim.add_class::<sgd::PySgd>()?;
    optim.add_class::<lr_scheduler::PySchedule>()?;
    optim.add_class::<lr_scheduler::PyLrScheduler>()?;
    nn.add_submodule(&optim)
}
