//! PyTree ownership stays in Python, rule validation and lookup stay in Rust.
use super::{PyPrimitive, PyProgram, PyTensorSpec, failure};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    prelude::*,
};
use rivet_core::autograd::{PrimitiveCapability, PrimitiveId, PrimitiveRef, PrimitiveRegistry};
use std::collections::HashMap;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPrimitiveId>()?;
    m.add_class::<PyPrimitiveCapability>()?;
    m.add_class::<PyPrimitiveRegistry>()
}

#[pyclass(name = "PrimitiveId", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Eq, PartialEq, Hash)]
pub(in crate::autograd) struct PyPrimitiveId(pub(in crate::autograd) PrimitiveId);

#[pymethods]
impl PyPrimitiveId {
    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }
    #[getter]
    fn version(&self) -> u64 {
        self.0.version()
    }
    #[getter]
    fn identity(&self) -> u64 {
        self.0.identity()
    }
}

#[pyclass(name = "PrimitiveCapability", module = "rivet.autograd", frozen)]
struct PyPrimitiveCapability(PrimitiveCapability);

#[pymethods]
impl PyPrimitiveCapability {
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }
    #[getter]
    fn version(&self) -> u64 {
        self.0.version
    }
    #[getter]
    fn transform(&self) -> &'static str {
        self.0.transform.name()
    }
    #[getter]
    fn supported(&self) -> bool {
        self.0.supported()
    }
    #[getter]
    fn restriction(&self) -> Option<&str> {
        self.0.restriction.as_deref()
    }
    #[getter]
    fn input_tangents(&self) -> Vec<&'static str> {
        self.0.input_tangents.iter().map(|t| t.name()).collect()
    }
    #[getter]
    fn outputs(&self) -> Vec<PyTensorSpec> {
        self.0
            .outputs
            .iter()
            .cloned()
            .map(|inner| PyTensorSpec { inner })
            .collect()
    }
}

#[pyclass(name = "PrimitiveRegistry", module = "rivet.autograd")]
#[derive(Default)]
struct PyPrimitiveRegistry {
    inner: PrimitiveRegistry,
    trees: HashMap<u64, Py<PyProgram>>,
}

#[pymethods]
impl PyPrimitiveRegistry {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for program in self.trees.values() {
            visit.call(program)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        *self = Self::default();
    }

    #[pyo3(signature=(dtype,*,device="cpu",order=1))]
    fn backend_capabilities(
        &self,
        dtype: &str,
        device: &str,
        order: usize,
    ) -> PyResult<Vec<(&'static str, bool, bool)>> {
        let device = crate::tensor::device_from_name(device)?;
        let dtype = crate::tensor::dtype_from_name(dtype)?;
        self.inner
            .backend_capabilities(&device, dtype, order)
            .map_err(failure)
    }
    #[getter]
    fn extensions(&self) -> Vec<PyPrimitiveId> {
        self.inner
            .extensions()
            .into_iter()
            .map(PyPrimitiveId)
            .collect()
    }

    /// Register a checked Program. Higher versions invalidate prior handles.
    fn register(
        &mut self,
        name: &str,
        version: u64,
        decomposition: Py<PyProgram>,
    ) -> PyResult<PyPrimitiveId> {
        let id = self
            .inner
            .register(name, version, decomposition.get().inner.clone())
            .map_err(failure)?;
        self.trees.insert(id.identity(), decomposition);
        Ok(PyPrimitiveId(id))
    }

    /// Resolve to an immutable Program callable with Tensor or Expr leaves.
    fn resolve(&self, py: Python<'_>, id: &PyPrimitiveId) -> PyResult<Py<PyProgram>> {
        self.inner.resolve(&id.0).map_err(failure)?;
        Ok(self.trees[&id.0.identity()].clone_ref(py))
    }

    /// Probe a flat input signature. Vmap maps leading axes of size two.
    /// Compile invokes the native compiler. Outputs are primal result specs.
    #[pyo3(signature=(op, inputs, transform="execute"))]
    fn query(
        &self,
        py: Python<'_>,
        op: &Bound<'_, PyAny>,
        inputs: Vec<Py<PyTensorSpec>>,
        transform: &str,
    ) -> PyResult<PyPrimitiveCapability> {
        let op = if let Ok(builtin) = op.cast::<PyPrimitive>() {
            PrimitiveRef::Builtin(&builtin.get().inner)
        } else {
            PrimitiveRef::Extension(&op.cast::<PyPrimitiveId>()?.get().0)
        };
        let inputs = inputs
            .into_iter()
            .map(|spec| spec.get().inner.clone())
            .collect::<Vec<_>>();
        let transform = transform.parse().map_err(failure)?;
        py.detach(|| self.inner.query(op, &inputs, transform))
            .map(PyPrimitiveCapability)
            .map_err(failure)
    }
}
