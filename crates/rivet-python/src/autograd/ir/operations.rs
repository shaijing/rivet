//! Flat SSA operation metadata and composition of portable programs.
use super::{PyProgram, PyTensorSpec, Tree, failure, frozen::PyFrozenProgram};
use pyo3::prelude::*;
use rivet_core::ir::{FrozenBuilder, OperationInfo, Producer, ValueInfo};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFrozenBuilder>()?;
    m.add_class::<PyOperationInfo>()?;
    m.add_class::<PyValueInfo>()?;
    m.add_class::<PyProducer>()
}

#[pyclass(name = "OperationInfo", module = "rivet.autograd", frozen)]
struct PyOperationInfo(OperationInfo);

#[pymethods]
impl PyOperationInfo {
    #[getter]
    fn kind(&self) -> super::catalog::PyOpKind {
        super::catalog::PyOpKind(self.0.kind)
    }
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name
    }
    #[getter]
    fn source(&self) -> usize {
        self.0.source
    }
    #[getter]
    fn operands(&self) -> Vec<usize> {
        self.0.operands.clone()
    }
    #[getter]
    fn results(&self) -> Vec<usize> {
        self.0.results.clone()
    }
}

#[pyclass(name = "Producer", module = "rivet.autograd", frozen)]
struct PyProducer(Producer);

#[pymethods]
impl PyProducer {
    #[getter]
    fn argument(&self) -> Option<usize> {
        match self.0 {
            Producer::Argument(i) => Some(i),
            _ => None,
        }
    }
    #[getter]
    fn operation(&self) -> Option<usize> {
        match self.0 {
            Producer::Operation { operation, .. } => Some(operation),
            _ => None,
        }
    }
    #[getter]
    fn result(&self) -> Option<usize> {
        match self.0 {
            Producer::Operation { result, .. } => Some(result),
            _ => None,
        }
    }
}

#[pyclass(name = "ValueInfo", module = "rivet.autograd", frozen)]
struct PyValueInfo(ValueInfo);

#[pymethods]
impl PyValueInfo {
    #[getter]
    fn value_type(&self) -> super::types::PyValueType {
        super::types::PyValueType(self.0.ty.clone())
    }
    #[getter]
    fn tangent_type(&self) -> super::types::PyTangentType {
        super::types::PyTangentType(self.0.ty.tangent())
    }
    #[getter]
    fn spec(&self) -> PyTensorSpec {
        PyTensorSpec {
            inner: self.0.spec.clone(),
        }
    }
    #[getter]
    fn producer(&self) -> PyProducer {
        PyProducer(self.0.producer)
    }
}

#[pymethods]
impl PyProgram {
    #[getter]
    fn operations(&self) -> Vec<PyOperationInfo> {
        self.inner
            .operations()
            .cloned()
            .map(PyOperationInfo)
            .collect()
    }
    #[getter]
    fn values(&self) -> Vec<PyValueInfo> {
        self.inner.values().into_iter().map(PyValueInfo).collect()
    }
}

#[pymethods]
impl PyFrozenProgram {
    #[getter]
    fn operations(&self) -> Vec<PyOperationInfo> {
        self.inner
            .operations()
            .cloned()
            .map(PyOperationInfo)
            .collect()
    }
    #[getter]
    fn values(&self) -> Vec<PyValueInfo> {
        self.inner.values().into_iter().map(PyValueInfo).collect()
    }
    #[getter]
    fn outputs(&self) -> Vec<usize> {
        self.inner.outputs().to_vec()
    }
    fn as_program(&self, py: Python<'_>) -> PyResult<PyProgram> {
        Ok(PyProgram {
            inner: py.detach(|| self.inner.as_program()).map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}

/// Build a flat program. Input IDs start at zero and calls allocate result IDs.
#[pyclass(name = "FrozenBuilder", module = "rivet.autograd")]
struct PyFrozenBuilder(FrozenBuilder);

#[pymethods]
impl PyFrozenBuilder {
    #[new]
    fn new(inputs: Vec<PyRef<'_, PyTensorSpec>>) -> PyResult<Self> {
        let specs = inputs.iter().map(|s| s.inner.clone()).collect::<Vec<_>>();
        FrozenBuilder::new(&specs).map(Self).map_err(failure)
    }
    /// Select flattened callee outputs by position. Use [] for effects only.
    #[pyo3(signature=(body,operands,*,outputs=None))]
    fn call(
        &mut self,
        body: &PyFrozenProgram,
        operands: Vec<usize>,
        outputs: Option<Vec<usize>>,
    ) -> PyResult<Vec<usize>> {
        self.0
            .call(&body.inner, &operands, outputs.as_deref())
            .map_err(failure)
    }
    /// Return a snapshot with a flat tuple of tensor outputs.
    fn finish(&self, py: Python<'_>, outputs: Vec<usize>) -> PyResult<PyFrozenProgram> {
        let inner = py.detach(|| self.0.finish(&outputs)).map_err(failure)?;
        let leaves = |n| Tree::Tuple((0..n).map(|_| Tree::Tensor).collect());
        Ok(PyFrozenProgram {
            input: leaves(inner.inputs().len()),
            output: leaves(outputs.len()),
            inner,
        })
    }
}
