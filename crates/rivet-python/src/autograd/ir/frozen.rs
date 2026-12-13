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

/// Direct Pliron linearization with independent residuals for every call.
#[pyclass(name = "IrLinearization", module = "rivet.autograd", frozen)]
pub(super) struct PyIrLinearization {
    inner: rivet_core::ir::IrLinearization,
    input: Tree,
    output: Tree,
}

#[pymethods]
impl PyProgram {
    /// Build primal, tangent and transposed tensor programs with the linear dialect.
    fn linearize_ir(&self, py: Python<'_>) -> PyResult<PyIrLinearization> {
        Ok(PyIrLinearization {
            inner: py.detach(|| self.inner.linearize_ir()).map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}

impl PyIrLinearization {
    fn arguments(&self, values: &Bound<'_, PyAny>) -> PyResult<Vec<rivet_core::Tensor>> {
        let mut inputs = Vec::new();
        self.input.arguments(values, &mut inputs, |v| {
            Ok(v.cast::<PyTensor>()?.get().inner.clone())
        })?;
        Ok(inputs)
    }

    fn residual_tree(&self) -> Tree {
        Tree::Tuple(
            (0..self.inner.residual_count())
                .map(|_| Tree::Tensor)
                .collect(),
        )
    }
}

#[pymethods]
impl PyIrLinearization {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }

    #[getter]
    fn residual_count(&self) -> usize {
        self.inner.residual_count()
    }

    #[getter]
    fn linear_ir(&self) -> &str {
        self.inner.linear_ir()
    }

    #[getter]
    fn transpose_ir(&self) -> &str {
        self.inner.transpose_ir()
    }

    #[getter]
    fn primal(&self, py: Python<'_>) -> PyFrozenProgram {
        PyFrozenProgram {
            inner: self.inner.primal().clone(),
            input: self.input.copy(py, true),
            output: Tree::Tuple(vec![self.output.copy(py, true), self.residual_tree()]),
        }
    }

    #[getter]
    fn linear(&self, py: Python<'_>) -> PyFrozenProgram {
        PyFrozenProgram {
            inner: self.inner.linear().clone(),
            input: Tree::Tuple(vec![self.residual_tree(), self.input.copy(py, false)]),
            output: self.output.copy(py, false),
        }
    }

    #[getter]
    fn transposed(&self, py: Python<'_>) -> PyFrozenProgram {
        PyFrozenProgram {
            inner: self.inner.transposed().clone(),
            input: Tree::Tuple(vec![self.residual_tree(), self.output.copy(py, false)]),
            output: self.input.copy(py, false),
        }
    }

    #[pyo3(signature=(*args))]
    fn run(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.primal(py).__call__(py, args)
    }

    fn jvp(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        directions: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let xs = self.arguments(inputs)?;
        let mut ds = Vec::new();
        self.input.seeds(directions, &mut ds)?;
        let (ys, dy) = py.detach(|| self.inner.jvp(&xs, &ds)).map_err(failure)?;
        Ok((
            self.output.rebuild(py, &mut ys.into_iter())?,
            self.output.derivatives(py, dy)?,
        ))
    }

    fn vjp(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        seeds: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let xs = self.arguments(inputs)?;
        let mut cotangents = Vec::new();
        self.output.seeds(seeds, &mut cotangents)?;
        let gradients = py
            .detach(|| self.inner.vjp(&xs, &cotangents))
            .map_err(failure)?;
        self.input.derivatives(py, gradients)
    }

    #[pyo3(signature=(*args))]
    fn grad(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let xs = self.arguments(args.as_any())?;
        let gradients = py.detach(|| self.inner.grad(&xs)).map_err(failure)?;
        self.input.derivatives(py, gradients)
    }
}
