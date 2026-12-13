//! Python only converts policy values and immutable residual metadata.
use super::{PyTensorSpec, types::PyValueType};
use pyo3::prelude::*;
use rivet_core::ir::{RematPolicy, ResidualInfo, ResidualSchema, ResidualSource};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPolicy>()?;
    m.add_class::<PySource>()?;
    m.add_class::<PyInfo>()?;
    m.add_class::<PyCost>()?;
    m.add_class::<PySchema>()
}

#[pyclass(name = "RematPolicy", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PyPolicy(RematPolicy);
pub(super) fn policy(p: Option<&PyPolicy>) -> RematPolicy {
    p.map(|v| v.0).unwrap_or_default()
}
#[pymethods]
impl PyPolicy {
    #[classattr]
    #[pyo3(name = "SaveAll")]
    const SAVE_ALL: Self = Self(RematPolicy::SaveAll);
    #[classattr]
    #[pyo3(name = "RecomputeAll")]
    const RECOMPUTE_ALL: Self = Self(RematPolicy::RecomputeAll);
    #[classattr]
    #[pyo3(name = "SaveMatmul")]
    const SAVE_MATMUL: Self = Self(RematPolicy::SaveMatmul);
    #[classattr]
    #[pyo3(name = "SaveExpensiveOps")]
    const SAVE_EXPENSIVE_OPS: Self = Self(RematPolicy::SaveExpensiveOps);
    #[staticmethod]
    #[pyo3(name = "MemoryBudget")]
    fn memory_budget(bytes: usize) -> Self {
        Self(RematPolicy::MemoryBudget(bytes))
    }
    fn __repr__(&self) -> String {
        format!("RematPolicy.{:?}", self.0)
    }
}
#[pyclass(name = "ResidualSource", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PySource(ResidualSource);
#[pymethods]
impl PySource {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            ResidualSource::Input(_) => "input",
            ResidualSource::Output(_) => "output",
            ResidualSource::Intermediate(_) => "intermediate",
            ResidualSource::Constant(_) => "constant",
            ResidualSource::Recomputed(_) => "recomputed",
        }
    }
    #[getter]
    fn index(&self) -> usize {
        match self.0 {
            ResidualSource::Input(i)
            | ResidualSource::Output(i)
            | ResidualSource::Intermediate(i)
            | ResidualSource::Constant(i)
            | ResidualSource::Recomputed(i) => i,
        }
    }
    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}
#[pyclass(name = "ResidualInfo", module = "rivet.autograd", frozen)]
struct PyInfo(ResidualInfo);
#[pymethods]
impl PyInfo {
    #[getter]
    fn source(&self) -> PySource {
        PySource(self.0.source)
    }
    #[getter]
    fn value_id(&self) -> usize {
        self.0.value_id
    }
    #[getter]
    fn value_type(&self) -> PyValueType {
        PyValueType(self.0.ty.clone())
    }
    #[getter]
    fn bytes(&self) -> usize {
        self.0.bytes
    }
    #[getter]
    fn consumers(&self) -> Vec<usize> {
        self.0.consumers.clone()
    }
}
#[pyclass(name = "ResidualSchema", module = "rivet.autograd", frozen)]
pub(super) struct PySchema(pub(super) ResidualSchema);
#[pymethods]
impl PySchema {
    #[getter]
    fn cost(&self) -> PyCost {
        let c = self.0.cost();
        PyCost {
            compute_flops: c.compute_flops,
            saved_bytes: c.saved_bytes,
            transfer_bytes: c.transfer_bytes,
        }
    }
    #[getter]
    fn specs(&self) -> Vec<PyTensorSpec> {
        self.0
            .specs()
            .iter()
            .cloned()
            .map(|inner| PyTensorSpec { inner })
            .collect()
    }
    #[getter]
    fn saved(&self) -> Vec<PyInfo> {
        self.0.saved().iter().cloned().map(PyInfo).collect()
    }
    #[getter]
    fn recomputed(&self) -> Vec<PyInfo> {
        self.0.recomputed().iter().cloned().map(PyInfo).collect()
    }
    #[getter]
    fn saved_bytes(&self) -> usize {
        self.0.saved_bytes()
    }
    #[getter]
    fn activation_bytes(&self) -> usize {
        self.0.activation_bytes()
    }
}

#[pyclass(name = "RematCost", module = "rivet.autograd", frozen, get_all)]
struct PyCost {
    compute_flops: u64,
    saved_bytes: usize,
    transfer_bytes: usize,
}
