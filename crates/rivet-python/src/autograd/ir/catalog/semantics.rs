use super::{PyOpKind, PySchema, bounds};
use pyo3::{exceptions::PyValueError, prelude::*};
use rivet_core::ops::{AttrSchema, IndexDirection, IndexMode, OpKind, Signature};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySignature>()?;
    m.add_class::<PyAttr>()
}
#[pymethods]
impl PyOpKind {
    #[staticmethod]
    #[pyo3(signature=(*,category=None,kernel=None,implementation=None,dialect=None))]
    fn query(
        category: Option<&str>,
        kernel: Option<&str>,
        implementation: Option<&str>,
        dialect: Option<&str>,
    ) -> Vec<Self> {
        OpKind::query(category, kernel, implementation, dialect)
            .map(Self)
            .collect()
    }
    #[staticmethod]
    #[pyo3(signature=(mode,*,transpose=false))]
    fn indexed(mode: &str, transpose: bool) -> PyResult<Self> {
        let mode = match mode {
            "select" => IndexMode::Select,
            "gather" => IndexMode::Gather,
            _ => return Err(PyValueError::new_err("expected select or gather")),
        };
        Ok(Self(OpKind::indexed(
            mode,
            if transpose {
                IndexDirection::Transpose
            } else {
                IndexDirection::Forward
            },
        )))
    }
    #[getter]
    fn aliases(&self) -> Vec<&'static str> {
        self.0.aliases().collect()
    }
    #[getter]
    fn is_runtime_only(&self) -> bool {
        self.0.is_runtime_only()
    }
    #[getter]
    fn is_ir_only(&self) -> bool {
        self.0.is_ir_only()
    }
    #[getter]
    fn is_composite(&self) -> bool {
        self.0.is_composite()
    }
    #[getter]
    fn is_primitive(&self) -> bool {
        self.0.is_primitive()
    }
    #[getter]
    fn is_staged(&self) -> bool {
        self.0.is_staged()
    }
    #[getter]
    fn has_device_api(&self) -> bool {
        self.0.has_device_api()
    }
    fn depends_on(&self, other: &Self) -> bool {
        self.0.depends_on(other.0)
    }
    #[pyo3(signature=(*,transitive=false))]
    fn dependents(&self, transitive: bool) -> Vec<Self> {
        self.0.dependents(transitive).map(Self).collect()
    }
}
#[pyclass(name = "OpSignature", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PySignature(Signature);
#[pymethods]
impl PySignature {
    #[getter]
    fn operands(&self) -> (usize, Option<usize>) {
        bounds(self.0.operands)
    }
    #[getter]
    fn results(&self) -> (usize, Option<usize>) {
        bounds(self.0.results)
    }
    #[getter]
    fn relation(&self) -> String {
        format!("{:?}", self.0.relation)
    }
    fn accepts(&self, inputs: usize, outputs: usize) -> bool {
        self.0.accepts(inputs, outputs)
    }
}
#[pyclass(name = "AttrSchema", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PyAttr(AttrSchema);
#[pymethods]
impl PyAttr {
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name
    }
    #[getter]
    fn kind(&self) -> String {
        format!("{:?}", self.0.kind)
    }
    #[getter]
    fn required(&self) -> bool {
        self.0.required
    }
}

type Form = (&'static str, (usize, Option<usize>));
#[pymethods]
impl PySchema {
    #[getter]
    fn signature(&self) -> PySignature {
        PySignature(self.0.signature())
    }
    #[getter]
    fn device_signature(&self) -> Option<PySignature> {
        self.0.device_signature().map(PySignature)
    }
    #[getter]
    fn attributes(&self) -> Vec<PyAttr> {
        self.0.attributes().iter().copied().map(PyAttr).collect()
    }
    fn has_attribute(&self, name: &str) -> bool {
        self.0.has_attribute(name)
    }
    #[getter]
    fn dialect_forms(&self) -> Vec<Form> {
        self.0
            .kind
            .dialect_forms()
            .iter()
            .map(|f| (f.name, bounds(f.operands)))
            .collect()
    }
    #[getter]
    fn memory(&self) -> String {
        format!("{:?}", self.0.memory())
    }
    #[getter]
    fn structure(&self) -> String {
        format!("{:?}", self.0.structure())
    }
    #[getter]
    fn type_rule(&self) -> String {
        format!("{:?}", self.0.type_rule())
    }
    #[getter]
    fn shape_rule(&self) -> String {
        format!("{:?}", self.0.shape_rule())
    }
    #[getter]
    fn kernel_selector(&self) -> String {
        format!("{:?}", self.0.kernel_selector())
    }
    #[getter]
    fn runtime_reason(&self) -> Option<String> {
        self.0.runtime_reason().map(|v| format!("{v:?}"))
    }
    #[getter]
    fn traits(&self) -> Vec<&'static str> {
        self.0.traits().collect()
    }
    #[getter]
    fn required_dependencies(&self) -> Vec<PyOpKind> {
        self.0
            .decomposition()
            .into_iter()
            .flat_map(|d| d.required.iter().copied())
            .map(PyOpKind)
            .collect()
    }
    #[getter]
    fn optional_dependencies(&self) -> Vec<PyOpKind> {
        self.0
            .decomposition()
            .into_iter()
            .flat_map(|d| d.optional())
            .map(PyOpKind)
            .collect()
    }
}
