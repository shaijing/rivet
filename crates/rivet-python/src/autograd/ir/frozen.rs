use super::{PyProgram, Tree, failure, specs};
use crate::tensor::PyTensor;
use pyo3::{
    class::{PyTraverseError, PyVisit},
    prelude::*,
    types::PyTuple,
};
use rivet_core::autograd::FrozenProgram;

#[pyclass(name = "FrozenProgram", module = "rivet.autograd", frozen)]
pub(super) struct PyFrozenProgram {
    inner: FrozenProgram,
    input: Tree,
    output: Tree,
}

#[pymethods]
impl PyProgram {
    /// Freeze verified Pliron SSA into an independent reference interpreter.
    #[pyo3(signature = (*, cse=false))]
    fn freeze(&self, py: Python<'_>, cse: bool) -> PyResult<PyFrozenProgram> {
        Ok(PyFrozenProgram {
            inner: py.detach(|| self.inner.freeze(cse)).map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}

#[pymethods]
impl PyFrozenProgram {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }

    #[getter]
    fn input_specs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        specs(py, &self.input, self.inner.inputs())
    }

    #[getter]
    fn output_specs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        specs(py, &self.output, &self.inner.output_specs())
    }

    #[getter]
    fn effects(&self) -> Vec<super::PyProgramEffect> {
        self.inner
            .effects()
            .iter()
            .cloned()
            .map(super::PyProgramEffect)
            .collect()
    }

    #[getter]
    fn source_indices(&self) -> Vec<usize> {
        self.inner.source_indices()
    }

    #[getter]
    fn instruction_count(&self) -> usize {
        self.inner.instruction_count()
    }

    #[pyo3(signature = (*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut inputs = Vec::with_capacity(self.inner.inputs().len());
        self.input.arguments(args.as_any(), &mut inputs, |value| {
            Ok(value.cast::<PyTensor>()?.get().inner.clone())
        })?;
        let outputs = py.detach(|| self.inner.run(&inputs)).map_err(failure)?;
        self.output.rebuild(py, &mut outputs.into_iter())
    }
}
