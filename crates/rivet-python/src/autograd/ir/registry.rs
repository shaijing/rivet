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
    m.add_class::<PyDefinition>()?;
    m.add_class::<PyRule>()?;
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
pub(super) struct PyPrimitiveRegistry {
    pub(super) inner: PrimitiveRegistry,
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

use super::Tree;
use pyo3::types::PyTuple;
use pyo3::types::{IntoPyDict, PyDict};
use rivet_core::ir::{PrimitiveDefinition, PrimitiveRule, PrimitiveTransform};

/// Static rule coverage. Restrictions describe the family, not a particular signature.
#[pyclass(name = "PrimitiveRule", module = "rivet.autograd", frozen)]
pub(super) struct PyRule(pub(super) PrimitiveRule);
pub(super) fn coverage_dict(
    py: Python<'_>,
    rows: impl Iterator<Item = (PrimitiveTransform, Option<&'static str>)>,
) -> PyResult<Bound<'_, PyDict>> {
    rows.map(|(t, reason)| (t.name(), reason)).into_py_dict(py)
}
#[pymethods]
impl PyRule {
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name
    }
    #[getter]
    fn arity(&self) -> Option<usize> {
        self.0.rules.arity
    }
    #[getter]
    fn version(&self) -> u64 {
        self.0.rules.version
    }
    #[getter]
    fn abstract_eval(&self) -> &'static str {
        self.0.rules.abstract_eval.name()
    }
    #[getter]
    fn linearize(&self) -> &'static str {
        self.0.rules.linearize.name()
    }
    #[getter]
    fn batching(&self) -> &'static str {
        self.0.rules.batching.name()
    }
    #[getter]
    fn partial_eval(&self) -> &'static str {
        self.0.rules.partial_eval.name()
    }
    #[getter]
    fn effects(&self) -> &'static str {
        self.0.rules.effects.name()
    }
    #[getter]
    fn jet(&self) -> &'static str {
        self.0.rules.jet.name()
    }
    #[getter]
    fn native(&self) -> &'static str {
        self.0.native().name()
    }
    #[getter]
    fn cuda(&self) -> &'static str {
        self.0.cuda().name()
    }
    #[getter]
    fn jvp(&self) -> &'static str {
        self.0
            .algorithm(PrimitiveTransform::Jvp)
            .expect("JVP selector")
    }
    fn algorithm(&self, transform: &str) -> PyResult<Option<&'static str>> {
        Ok(self.0.algorithm(transform.parse().map_err(failure)?))
    }
    fn coverage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        coverage_dict(py, self.0.coverage())
    }
    fn restriction(&self, transform: &str) -> PyResult<Option<&'static str>> {
        Ok(self.0.restriction(transform.parse().map_err(failure)?))
    }
}

#[pyclass(name = "PrimitiveDefinition", module = "rivet.autograd", frozen)]
pub(super) struct PyDefinition {
    pub(super) inner: PrimitiveDefinition,
    pub(super) program: Py<PyProgram>,
}
impl PyDefinition {
    fn transformed(&self, py: Python<'_>, inner: PrimitiveDefinition) -> PyResult<Self> {
        let program = Py::new(
            py,
            self.program.get().with_program(py, inner.program().clone()),
        )?;
        Ok(Self { inner, program })
    }
}
#[pymethods]
impl PyDefinition {
    #[new]
    fn new(name: &str, version: u64, program: Py<PyProgram>) -> PyResult<Self> {
        let inner = PrimitiveDefinition::new(name, version, program.get().inner.clone())
            .map_err(failure)?;
        Ok(Self { inner, program })
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.program)
    }
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }
    #[getter]
    fn version(&self) -> u64 {
        self.inner.version()
    }
    #[getter]
    fn id(&self) -> Option<PyPrimitiveId> {
        self.inner.id().cloned().map(PyPrimitiveId)
    }
    #[getter]
    fn program(&self, py: Python<'_>) -> Py<PyProgram> {
        self.program.clone_ref(py)
    }
    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.program.get().__call__(py, args)
    }
    fn with_jvp(&self, py: Python<'_>, rule: &PyProgram) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.clone().with_jvp(&rule.inner))
            .map_err(failure)?;
        self.transformed(py, inner)
    }
    #[pyo3(signature=(rule,*,supports_higher_order=false))]
    fn with_vjp(
        &self,
        py: Python<'_>,
        rule: &PyProgram,
        supports_higher_order: bool,
    ) -> PyResult<Self> {
        let inner = py
            .detach(|| {
                self.inner
                    .clone()
                    .with_vjp(&rule.inner, supports_higher_order)
            })
            .map_err(failure)?;
        self.transformed(py, inner)
    }
    fn query(&self, py: Python<'_>, transform: &str) -> PyResult<PyPrimitiveCapability> {
        let t = transform.parse().map_err(failure)?;
        Ok(PyPrimitiveCapability(py.detach(|| self.inner.query(t))))
    }
    fn matrix(&self, py: Python<'_>) -> Vec<PyPrimitiveCapability> {
        py.detach(|| self.inner.matrix())
            .into_iter()
            .map(PyPrimitiveCapability)
            .collect()
    }
}

#[pymethods]
impl PyPrimitiveRegistry {
    #[staticmethod]
    fn transform_descriptions(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
        PrimitiveTransform::ALL
            .iter()
            .map(|t| (t.name(), t.description()))
            .into_py_dict(py)
    }
    fn capability_matrix(&self) -> Vec<PyRule> {
        self.inner
            .capability_matrix()
            .into_iter()
            .map(PyRule)
            .collect()
    }
    fn matrix_markdown(&self) -> String {
        self.inner.matrix_markdown()
    }
    #[pyo3(signature=(definition,*,backends=None,lowerings=None))]
    fn register_primitive(
        &mut self,
        py: Python<'_>,
        definition: &PyDefinition,
        backends: Option<PyRefMut<'_, super::backend::Registry>>,
        lowerings: Option<std::collections::BTreeMap<String, Py<PyProgram>>>,
    ) -> PyResult<PyPrimitiveId> {
        let id = match (backends, lowerings) {
            (None, None) => self.inner.register_primitive(definition.inner.clone()),
            (Some(mut backends), Some(lowerings)) => {
                let rules = lowerings
                    .iter()
                    .map(|(name, p)| (name.as_str(), &p.get().inner))
                    .collect::<Vec<_>>();
                self.inner.register_with_lowerings(
                    definition.inner.clone(),
                    &mut backends.0,
                    &rules,
                )
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "provide backends and lowerings together",
                ));
            }
        }
        .map_err(failure)?;
        self.trees
            .insert(id.identity(), definition.program.clone_ref(py));
        Ok(PyPrimitiveId(id))
    }
    fn get(&self, py: Python<'_>, id: &PyPrimitiveId) -> PyResult<PyDefinition> {
        let inner = self.inner.get(&id.0).map_err(failure)?.clone();
        Ok(PyDefinition {
            inner,
            program: self.trees[&id.0.identity()].clone_ref(py),
        })
    }
    fn definition(
        &self,
        py: Python<'_>,
        op: &Bound<'_, PyAny>,
        inputs: Vec<Py<PyTensorSpec>>,
    ) -> PyResult<PyDefinition> {
        let specs = inputs
            .iter()
            .map(|x| x.get().inner.clone())
            .collect::<Vec<_>>();
        let op = if let Ok(p) = op.cast::<PyPrimitive>() {
            PrimitiveRef::Builtin(&p.get().inner)
        } else {
            PrimitiveRef::Extension(&op.cast::<PyPrimitiveId>()?.get().0)
        };
        let inner = py
            .detach(|| self.inner.definition(op, &specs))
            .map_err(failure)?;
        let program = if let Some(id) = inner.id() {
            self.trees[&id.identity()].clone_ref(py)
        } else {
            let p = inner.program();
            let tuple = |n| Tree::Tuple((0..n).map(|_| Tree::Tensor).collect());
            Py::new(
                py,
                PyProgram {
                    inner: p.clone(),
                    input: tuple(p.inputs().len()),
                    output: if p.outputs().len() == 1 {
                        Tree::Tensor
                    } else {
                        tuple(p.outputs().len())
                    },
                },
            )?
        };
        Ok(PyDefinition { inner, program })
    }
}

use super::mapping::Axes;

#[pymethods]
impl PyPrimitive {
    #[getter]
    fn rule(&self) -> PyRule {
        PyRule(PrimitiveRule {
            kind: self.inner.kind(),
            name: self.inner.name(),
            rules: self.inner.rule(),
        })
    }
}

#[pymethods]
impl PyDefinition {
    fn abstract_eval(&self) -> Vec<super::types::PyValueType> {
        self.inner
            .abstract_eval()
            .into_iter()
            .map(super::types::PyValueType)
            .collect()
    }
    #[getter]
    fn effects(&self) -> Vec<super::PyProgramEffect> {
        self.inner
            .effects()
            .into_iter()
            .map(super::PyProgramEffect)
            .collect()
    }
    #[pyo3(signature=(*,policy=None))]
    fn linearize(
        &self,
        py: Python<'_>,
        policy: Option<&super::residual::PyPolicy>,
    ) -> PyResult<super::linear::PyLinearizedProgram> {
        self.program.get().linearize(py, policy)
    }
    #[pyo3(signature=(known_inputs,*,policy="save"))]
    fn partial_eval(
        &self,
        py: Python<'_>,
        known_inputs: Vec<bool>,
        policy: &str,
    ) -> PyResult<super::partial::PyPartialEvalResult> {
        super::partial::partial_eval(py, self.program.get(), known_inputs, policy)
    }
    #[pyo3(signature=(size,in_axes=Axes::Axis(Some(0)),out_axes=Axes::Axis(Some(0)),*,randomness="error"))]
    fn vmap(
        &self,
        py: Python<'_>,
        size: usize,
        in_axes: Axes,
        out_axes: Axes,
        randomness: &str,
    ) -> PyResult<PyProgram> {
        self.program
            .get()
            .vmap(py, size, in_axes, out_axes, randomness)
    }
}
