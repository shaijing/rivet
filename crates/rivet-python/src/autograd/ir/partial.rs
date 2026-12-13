use super::residual::PySchema;
use super::{PyProgram, PyTensorSpec, Tree, failure, frozen::PyFrozenProgram};
use crate::tensor::PyTensor;
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::PyValueError,
    prelude::*,
    types::PyTuple,
};
use rivet_core::ir::{OutputMapping, PartialEvalPolicy, PartialEvalResult};

#[pyclass(name = "PartialEvalResult", module = "rivet.autograd", frozen)]
pub(super) struct PyPartialEvalResult {
    inner: PartialEvalResult,
    input: Tree,
    output: Tree,
}

fn leaves(count: usize) -> Tree {
    Tree::Tuple((0..count).map(|_| Tree::Tensor).collect())
}

/// Split by a boolean per flattened tensor input. No tensors are evaluated.
#[pyfunction(signature=(program, known_inputs, *, policy="save"))]
pub(super) fn partial_eval(
    py: Python<'_>,
    program: &PyProgram,
    known_inputs: Vec<bool>,
    policy: &str,
) -> PyResult<PyPartialEvalResult> {
    program.partial_eval(py, known_inputs, policy)
}

#[pymethods]
impl PyProgram {
    /// Split by input leaf. Use 'recompute' to save only input dependencies.
    #[pyo3(signature=(known_inputs, *, policy="save"))]
    fn partial_eval(
        &self,
        py: Python<'_>,
        known_inputs: Vec<bool>,
        policy: &str,
    ) -> PyResult<PyPartialEvalResult> {
        let policy = match policy {
            "save" => PartialEvalPolicy::Save,
            "recompute" => PartialEvalPolicy::Recompute,
            _ => {
                return Err(PyValueError::new_err(
                    "expected policy 'save' or 'recompute'",
                ));
            }
        };
        let inner = py
            .detach(|| self.inner.partial_eval(&known_inputs, &policy))
            .map_err(failure)?;
        Ok(PyPartialEvalResult {
            inner,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}

#[pymethods]
impl PyPartialEvalResult {
    #[getter]
    fn residual_schema(&self) -> PySchema {
        PySchema(self.inner.residuals.clone())
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }

    #[getter]
    fn known_inputs(&self) -> Vec<bool> {
        self.inner.known_inputs().to_vec()
    }

    #[getter]
    fn residuals(&self) -> Vec<PyTensorSpec> {
        self.inner
            .residuals
            .specs()
            .iter()
            .cloned()
            .map(|inner| PyTensorSpec { inner })
            .collect()
    }

    #[getter]
    fn output_mapping(&self) -> Vec<(&'static str, usize)> {
        self.inner
            .output_mapping
            .iter()
            .map(|m| match *m {
                OutputMapping::Known(i) => ("known", i),
                OutputMapping::Unknown(i) => ("unknown", i),
                OutputMapping::ForwardedInput(i) => ("forwarded_input", i),
            })
            .collect()
    }

    /// known(*known_leaves) returns (known_outputs, residuals).
    #[getter]
    fn known(&self) -> PyFrozenProgram {
        let inner = self.inner.known.clone();
        PyFrozenProgram {
            input: leaves(inner.inputs().len()),
            output: Tree::Tuple(vec![
                leaves(self.inner.known_output_count()),
                leaves(self.inner.residuals.specs().len()),
            ]),
            inner,
        }
    }

    /// unknown(residuals, *unknown_leaves) returns the dynamic output tuple.
    #[getter]
    fn unknown(&self) -> PyFrozenProgram {
        let inner = self.inner.unknown.clone();
        let count = self.inner.residuals.specs().len();
        let mut args = vec![leaves(count)];
        args.extend((count..inner.inputs().len()).map(|_| Tree::Tensor));
        PyFrozenProgram {
            input: Tree::Tuple(args),
            output: leaves(inner.output_specs().len()),
            inner,
        }
    }

    /// Run both stages with the original input and output PyTrees.
    #[pyo3(signature=(*args))]
    fn run(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut inputs = Vec::new();
        self.input.arguments(args.as_any(), &mut inputs, |v| {
            Ok(v.cast::<PyTensor>()?.get().inner.clone())
        })?;
        let outputs = py.detach(|| self.inner.run(&inputs)).map_err(failure)?;
        self.output.rebuild(py, &mut outputs.into_iter())
    }
}
