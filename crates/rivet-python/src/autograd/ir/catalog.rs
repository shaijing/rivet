//! Device API spellings and canonical operation schemas are owned by Rust.
mod semantics;
use super::{
    PyPrimitive, PyProgram, failure,
    registry::{PyDefinition, PyPrimitiveRegistry, PyRule},
};
use crate::tensor::{device_from_name, dtype_from_name};
use pyo3::{exceptions::PyValueError, prelude::*};
use rivet_core::{
    Arity, OpKind, OpSchema,
    ir::{OperationCapability, PrimitiveDefinition},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOpKind>()?;
    m.add_class::<PySchema>()?;
    semantics::register(m)?;
    m.add_class::<PyCapability>()
}

#[pyclass(name = "OpKind", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PyOpKind(pub(super) OpKind);

#[pymethods]
impl PyOpKind {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        name.parse()
            .map(Self)
            .map_err(|e| PyValueError::new_err(format!("{e}")))
    }
    #[staticmethod]
    fn all() -> Vec<Self> {
        OpKind::ALL.iter().copied().map(Self).collect()
    }
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }
    #[getter]
    fn schema(&self) -> PySchema {
        PySchema(self.0.schema())
    }
    #[getter]
    fn kernel_kind(&self) -> Option<Self> {
        self.0.kernel_kind().map(Self)
    }
    #[getter]
    fn leaves(&self) -> Vec<Self> {
        self.0.leaf_kinds().iter().copied().map(Self).collect()
    }
    fn dialect_for(&self, arity: usize) -> Option<&'static str> {
        self.0.dialect_for(arity)
    }
    fn __repr__(&self) -> String {
        format!("OpKind('{}')", self.name())
    }
}

fn bounds(a: Arity) -> (usize, Option<usize>) {
    (a.min(), a.max())
}

#[pyclass(name = "OpSchema", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PySchema(OpSchema);

#[pymethods]
impl PySchema {
    #[getter]
    fn kind(&self) -> PyOpKind {
        PyOpKind(self.0.kind)
    }
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name
    }
    #[getter]
    fn dialect(&self) -> Option<&'static str> {
        self.0.dialect
    }
    #[getter]
    fn operands(&self) -> (usize, Option<usize>) {
        bounds(self.0.operands)
    }
    #[getter]
    fn results(&self) -> (usize, Option<usize>) {
        bounds(self.0.results)
    }
    #[getter]
    fn category(&self) -> &'static str {
        self.0.category.name()
    }
    #[getter]
    fn effects(&self) -> &'static str {
        self.0.effects.name()
    }
    #[getter]
    fn kernel(&self) -> &'static str {
        self.0.kernel.name()
    }
    #[getter]
    fn implementation(&self) -> &'static str {
        self.0.implementation.name()
    }
    #[getter]
    fn dependencies(&self) -> Vec<PyOpKind> {
        self.0
            .dependencies()
            .iter()
            .copied()
            .map(PyOpKind)
            .collect()
    }
    fn accepts(&self, inputs: usize, outputs: usize) -> bool {
        self.0.accepts(inputs, outputs)
    }
}

#[pyclass(name = "OperationCapability", module = "rivet.autograd", frozen)]
struct PyCapability(OperationCapability);

#[pymethods]
impl PyCapability {
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }
    #[getter]
    fn kind(&self) -> PyOpKind {
        PyOpKind(self.0.kind)
    }
    #[getter]
    fn backend(&self) -> Option<&'static str> {
        self.0.backend.map(|op| op.name())
    }
    #[getter]
    fn tensor_arity(&self) -> Option<(usize, Option<usize>)> {
        self.0.backend.map(|op| bounds(op.tensor_arity()))
    }
    #[getter]
    fn dtype(&self) -> &'static str {
        self.0.dtype.name()
    }
    #[getter]
    fn order(&self) -> usize {
        self.0.order
    }
    #[getter]
    fn forward(&self) -> Option<bool> {
        self.0.forward
    }
    #[getter]
    fn backward(&self) -> Option<bool> {
        self.0.backward
    }
    #[getter]
    fn rules(&self) -> Vec<PyRule> {
        self.0.rules.iter().copied().map(PyRule).collect()
    }
    fn coverage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        super::registry::coverage_dict(py, self.0.coverage())
    }
    fn restriction(&self, transform: &str) -> PyResult<Option<&'static str>> {
        Ok(self.0.restriction(transform.parse().map_err(failure)?))
    }
}

#[pymethods]
impl PyPrimitiveRegistry {
    #[pyo3(signature=(name,dtype="float32",*,device="cpu",order=1))]
    fn operation(
        &self,
        name: &str,
        dtype: &str,
        device: &str,
        order: usize,
    ) -> PyResult<PyCapability> {
        self.inner
            .operation(
                name,
                &device_from_name(device)?,
                dtype_from_name(dtype)?,
                order,
            )
            .map(PyCapability)
            .map_err(failure)
    }
    #[pyo3(signature=(dtype="float32",*,device="cpu",order=1))]
    fn operation_catalog(
        &self,
        dtype: &str,
        device: &str,
        order: usize,
    ) -> PyResult<Vec<PyCapability>> {
        Ok(self
            .inner
            .operation_catalog(&device_from_name(device)?, dtype_from_name(dtype)?, order)
            .map_err(failure)?
            .into_iter()
            .map(PyCapability)
            .collect())
    }
    #[pyo3(signature=(dtype="float32",*,device="cpu",order=1))]
    fn operation_matrix_markdown(
        &self,
        dtype: &str,
        device: &str,
        order: usize,
    ) -> PyResult<String> {
        self.inner
            .operation_matrix_markdown(&device_from_name(device)?, dtype_from_name(dtype)?, order)
            .map_err(failure)
    }
}
#[pymethods]
impl PyPrimitive {
    #[getter]
    fn kind(&self) -> PyOpKind {
        PyOpKind(self.inner.kind())
    }
}
#[pymethods]
impl PyRule {
    #[getter]
    fn kind(&self) -> PyOpKind {
        PyOpKind(self.0.kind)
    }
}
#[pymethods]
impl PyDefinition {
    #[getter]
    fn kind(&self) -> Option<PyOpKind> {
        self.inner.kind().map(PyOpKind)
    }
    #[staticmethod]
    fn decomposition(kind: &PyOpKind, version: u64, program: Py<PyProgram>) -> PyResult<Self> {
        let inner =
            PrimitiveDefinition::decomposition(kind.0, version, program.get().inner.clone())
                .map_err(failure)?;
        Ok(Self { inner, program })
    }
}
