use super::residual::PySchema;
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
    pub(super) inner: FrozenProgram,
    pub(super) input: Tree,
    pub(super) output: Tree,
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
    #[pyo3(signature=(*,policy=None))]
    fn linearize_ir(
        &self,
        py: Python<'_>,
        policy: Option<&super::residual::PyPolicy>,
    ) -> PyResult<PyIrLinearization> {
        let policy = super::residual::policy(policy);
        Ok(PyIrLinearization {
            inner: py
                .detach(|| self.inner.linearize_ir_with_policy(policy))
                .map_err(failure)?,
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
    fn residual_schema(&self) -> PySchema {
        PySchema(self.inner.residual_schema().clone())
    }
    fn jvp_symbolic(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        directions: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        use super::super::transforms::{symbolic_leaf, symbolic_tree};
        let xs = self.arguments(inputs)?;
        let mut ds = vec![];
        self.input.seeds_with(directions, &mut ds, symbolic_leaf)?;
        let (ys, dy) = py
            .detach(|| self.inner.jvp_symbolic(&xs, &ds))
            .map_err(failure)?;
        Ok((
            self.output.rebuild(py, &mut ys.into_iter())?,
            symbolic_tree(py, &self.output, dy)?,
        ))
    }
    fn vjp_symbolic(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        seeds: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        use super::super::transforms::{symbolic_leaf, symbolic_tree};
        let xs = self.arguments(inputs)?;
        let mut ds = vec![];
        self.output.seeds_with(seeds, &mut ds, symbolic_leaf)?;
        let dx = py
            .detach(|| self.inner.vjp_symbolic(&xs, &ds))
            .map_err(failure)?;
        symbolic_tree(py, &self.input, dx)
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

#[pyclass(name = "StatefulProgram", module = "rivet.autograd")]
pub(super) struct PyStatefulProgram {
    inner: rivet_core::ir::StatefulProgram,
    input: Tree,
    output: Tree,
    state: Tree,
}

#[pymethods]
impl PyFrozenProgram {
    fn with_state(
        &self,
        py: Python<'_>,
        initial: &Bound<'_, PyAny>,
    ) -> PyResult<PyStatefulProgram> {
        let invalid =
            || pyo3::exceptions::PyValueError::new_err("expected (..., state) -> (output, state)");
        let (Tree::Tuple(args), Tree::Tuple(results)) = (&self.input, &self.output) else {
            return Err(invalid());
        };
        let (state, inputs) = args.split_last().ok_or_else(invalid)?;
        let [output, next] = results.as_slice() else {
            return Err(invalid());
        };
        let mut leaves = vec![];
        let tensor = |v: &Bound<'_, PyAny>| Ok(v.cast::<PyTensor>()?.get().inner.clone());
        state.arguments(initial, &mut leaves, tensor)?;
        next.arguments(initial, &mut vec![], tensor)?;
        // Compare positions even if two state leaves alias the same tensor.
        let paths = |tree: &Tree| {
            let mut paths = vec![];
            tree.paths("", &mut paths);
            paths
        };
        if paths(state) != paths(next) {
            return Err(invalid());
        }
        Ok(PyStatefulProgram {
            inner: self.inner.with_state(&leaves).map_err(failure)?,
            input: Tree::Tuple(inputs.iter().map(|t| t.copy(py, true)).collect()),
            output: output.copy(py, true),
            state: state.copy(py, true),
        })
    }
}

#[pymethods]
impl PyStatefulProgram {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)?;
        self.state.traverse(&visit)
    }
    #[getter]
    fn state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.state
            .rebuild(py, &mut self.inner.state().iter().cloned())
    }
    #[pyo3(signature=(*args))]
    fn __call__(&mut self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut inputs = vec![];
        self.input.arguments(args.as_any(), &mut inputs, |v| {
            Ok(v.cast::<PyTensor>()?.get().inner.clone())
        })?;
        let mut pending = self.inner.clone();
        let outputs = py.detach(|| pending.run(&inputs)).map_err(failure)?;
        let result = self.output.rebuild(py, &mut outputs.into_iter())?;
        self.inner = pending;
        Ok(result)
    }
}
