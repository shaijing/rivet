//! Python handles retain the Rust dimension AST, constraints and type rules.
use super::{PyExpr, PyPrimitive, PyProgram, PyTensor, PyTensorSpec, Tree, failure};
use crate::tensor::{device_from_name, dtype_from_name};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::PyValueError,
    prelude::*,
    types::{PyInt, PyTuple},
};
use rivet_core::ir::{
    AbstractEvaluation, DimExpr, ElementType, ShapeBindings, ShapeConstraint, ShapeExpr,
    SymbolicProgram, TangentType, TensorSpec, ValueType,
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDim>()?;
    m.add_class::<PyShape>()?;
    m.add_class::<PyConstraint>()?;
    m.add_class::<PyValueType>()?;
    m.add_class::<PyTangentType>()?;
    m.add_class::<PyEvaluation>()?;
    m.add_class::<PySymbolic>()?;
    m.add_class::<PyElement>()
}
fn error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn dim(x: &Bound<'_, PyAny>) -> PyResult<DimExpr> {
    if let Ok(d) = x.cast::<PyDim>() {
        return Ok(d.get().0.clone());
    }
    if let Ok(name) = x.extract::<String>() {
        if name.is_empty() {
            return Err(error("empty dimension name"));
        }
        return Ok(DimExpr::Symbol(name));
    }
    Ok(DimExpr::Static(x.cast_exact::<PyInt>()?.extract()?))
}
fn shape(x: &Bound<'_, PyAny>) -> PyResult<ShapeExpr> {
    if let Ok(d) = x.cast::<PyShape>() {
        return Ok(d.get().0.clone());
    }
    Ok(ShapeExpr(
        x.try_iter()?.map(|v| dim(&v?)).collect::<PyResult<_>>()?,
    ))
}
#[pyclass(name = "DimExpr", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PyDim(DimExpr);
#[pymethods]
impl PyDim {
    #[new]
    fn new(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(dim(value)?))
    }
    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(self.0.clone() + dim(rhs)?))
    }
    fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(dim(lhs)? + self.0.clone()))
    }
    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(self.0.clone() * dim(rhs)?))
    }
    fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(dim(lhs)? * self.0.clone()))
    }
    fn evaluate(&self, bindings: ShapeBindings) -> PyResult<usize> {
        self.0.evaluate(&bindings).map_err(error)
    }
    fn broadcast(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.0.broadcast(&dim(other)?).map(Self).map_err(error)
    }
    fn __repr__(&self) -> String {
        format!("DimExpr({:?})", self.0)
    }
}
#[pyclass(name = "ShapeExpr", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PyShape(ShapeExpr);
#[pymethods]
impl PyShape {
    #[new]
    fn new(dims: &Bound<'_, PyAny>) -> PyResult<Self> {
        shape(dims).map(Self)
    }
    #[getter]
    fn dims(&self) -> Vec<PyDim> {
        self.0.0.iter().cloned().map(PyDim).collect()
    }
    #[getter]
    fn elements(&self) -> PyDim {
        PyDim(self.0.elements())
    }
    fn evaluate(&self, bindings: ShapeBindings) -> PyResult<Vec<usize>> {
        self.0.evaluate(&bindings).map_err(error)
    }
    fn broadcast(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.0.broadcast(&shape(other)?).map(Self).map_err(error)
    }
    fn __repr__(&self) -> String {
        format!("ShapeExpr({:?})", self.0.0)
    }
}
#[pyclass(name = "ShapeConstraint", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PyConstraint(ShapeConstraint);
#[pymethods]
impl PyConstraint {
    #[staticmethod]
    fn equal(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(ShapeConstraint::Equal(dim(a)?, dim(b)?)))
    }
    #[staticmethod]
    fn broadcastable(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(ShapeConstraint::Broadcastable(dim(a)?, dim(b)?)))
    }
    #[staticmethod]
    fn at_least(a: &Bound<'_, PyAny>, n: usize) -> PyResult<Self> {
        Ok(Self(ShapeConstraint::AtLeast(dim(a)?, n)))
    }
    #[staticmethod]
    fn at_most(a: &Bound<'_, PyAny>, n: usize) -> PyResult<Self> {
        Ok(Self(ShapeConstraint::AtMost(dim(a)?, n)))
    }
    #[staticmethod]
    fn divisible(a: &Bound<'_, PyAny>, n: usize) -> PyResult<Self> {
        Ok(Self(ShapeConstraint::Divisible(dim(a)?, n)))
    }
    fn check(&self, bindings: ShapeBindings) -> PyResult<()> {
        self.0.check(&bindings).map_err(error)
    }
    fn __repr__(&self) -> String {
        format!("ShapeConstraint({:?})", self.0)
    }
}

#[pyclass(name = "ElementType", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PyElement(ElementType);
#[pymethods]
impl PyElement {
    #[classattr]
    #[pyo3(name = "Bool")]
    const BOOL: Self = Self(ElementType::Bool);
    #[classattr]
    #[pyo3(name = "U8")]
    const U8: Self = Self(ElementType::U8);
    #[classattr]
    #[pyo3(name = "U32")]
    const U32: Self = Self(ElementType::U32);
    #[classattr]
    #[pyo3(name = "I16")]
    const I16: Self = Self(ElementType::I16);
    #[classattr]
    #[pyo3(name = "I32")]
    const I32: Self = Self(ElementType::I32);
    #[classattr]
    #[pyo3(name = "I64")]
    const I64: Self = Self(ElementType::I64);
    #[classattr]
    #[pyo3(name = "F16")]
    const F16: Self = Self(ElementType::F16);
    #[classattr]
    #[pyo3(name = "BF16")]
    const BF16: Self = Self(ElementType::BF16);
    #[classattr]
    #[pyo3(name = "F32")]
    const F32: Self = Self(ElementType::F32);
    #[classattr]
    #[pyo3(name = "F64")]
    const F64: Self = Self(ElementType::F64);
    #[classattr]
    #[pyo3(name = "C64")]
    const C64: Self = Self(ElementType::C64);
    #[classattr]
    #[pyo3(name = "C128")]
    const C128: Self = Self(ElementType::C128);

    #[new]
    fn new(name: &str) -> PyResult<Self> {
        ElementType::parse(name).map(Self).map_err(error)
    }
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }
    #[getter]
    fn byte_width(&self) -> usize {
        self.0.byte_width()
    }
    #[getter]
    fn differentiable(&self) -> bool {
        self.0.differentiable()
    }
    fn __repr__(&self) -> String {
        format!("ElementType('{}')", self.name())
    }
}
#[pyclass(name = "ValueType", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct PyValueType(pub(super) ValueType);
#[pymethods]
impl PyValueType {
    #[staticmethod]
    #[pyo3(signature=(shape,dtype=None,*,weak_type=false))]
    fn tensor(
        shape: &Bound<'_, PyAny>,
        dtype: Option<&Bound<'_, PyAny>>,
        weak_type: bool,
    ) -> PyResult<Self> {
        let element = match dtype {
            None => ElementType::F64,
            Some(d) if d.is_instance_of::<PyElement>() => d.cast::<PyElement>()?.get().0,
            Some(d) => ElementType::parse(&d.extract::<String>()?).map_err(error)?,
        };
        Ok(Self(ValueType::tensor(
            element,
            self::shape(shape)?,
            weak_type,
        )))
    }
    #[staticmethod]
    fn index() -> Self {
        Self(ValueType::Index)
    }
    #[staticmethod]
    fn token(effect: String) -> Self {
        Self(ValueType::Token(effect))
    }
    #[staticmethod]
    #[pyo3(signature=(algorithm="default"))]
    fn random_key(algorithm: &str) -> Self {
        Self(ValueType::RandomKey(algorithm.to_owned()))
    }
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            ValueType::Tensor(_) => "tensor",
            ValueType::Token(_) => "token",
            ValueType::RandomKey(_) => "random_key",
            ValueType::Index => "index",
        }
    }
    #[getter]
    fn tag(&self) -> Option<&str> {
        match &self.0 {
            ValueType::Token(n) | ValueType::RandomKey(n) => Some(n),
            _ => None,
        }
    }
    #[getter]
    fn shape(&self) -> Option<PyShape> {
        self.0.as_tensor().ok().map(|t| PyShape(t.shape.clone()))
    }
    #[getter]
    fn dtype(&self) -> Option<&'static str> {
        self.0.as_tensor().ok().map(|t| t.dtype.name())
    }
    #[getter]
    fn weak_type(&self) -> bool {
        self.0.as_tensor().is_ok_and(|t| t.weak_type)
    }
    #[getter]
    fn tangent_type(&self) -> PyTangentType {
        PyTangentType(self.0.tangent())
    }
    #[pyo3(signature=(bindings=None,*,device="cpu"))]
    fn specialize(&self, bindings: Option<ShapeBindings>, device: &str) -> PyResult<PyTensorSpec> {
        Ok(PyTensorSpec {
            inner: TensorSpec::from_abstract(
                &self.0,
                &bindings.unwrap_or_default(),
                device_from_name(device)?,
            )
            .map_err(failure)?,
        })
    }
    fn __repr__(&self) -> String {
        format!("ValueType({:?})", self.0)
    }
}
#[pyclass(name = "TangentType", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct PyTangentType(pub(super) TangentType);
#[pymethods]
impl PyTangentType {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            TangentType::Tensor(_) => "tensor",
            TangentType::Float0(_) => "float0",
            TangentType::NoTangent => "no_tangent",
        }
    }
    #[getter]
    fn shape(&self) -> Option<PyShape> {
        match &self.0 {
            TangentType::Float0(s) => Some(PyShape(s.clone())),
            TangentType::Tensor(t) => Some(PyShape(t.shape.clone())),
            _ => None,
        }
    }
    #[getter]
    fn dtype(&self) -> Option<&'static str> {
        match &self.0 {
            TangentType::Tensor(t) => Some(t.dtype.name()),
            _ => None,
        }
    }
    fn __repr__(&self) -> String {
        format!("TangentType({:?})", self.0)
    }
}

#[pymethods]
impl PyTensorSpec {
    #[getter]
    fn value_type(&self) -> PyValueType {
        PyValueType(self.inner.value_type())
    }
    #[getter]
    fn tangent_type(&self) -> PyTangentType {
        PyTangentType(self.inner.tangent_type())
    }
}
#[pymethods]
impl PyExpr {
    #[pyo3(signature=(value,dtype="int64"))]
    fn integer(&self, value: i64, dtype: &str) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .integer(value, dtype_from_name(dtype)?)
                .map_err(failure)?,
        })
    }
}
#[pyclass(name = "AbstractEvaluation", module = "rivet.autograd", frozen)]
struct PyEvaluation(AbstractEvaluation);
#[pymethods]
impl PyEvaluation {
    #[getter]
    fn value(&self) -> PyValueType {
        PyValueType(self.0.value.clone())
    }
    #[getter]
    fn constraints(&self) -> Vec<PyConstraint> {
        self.0
            .constraints
            .iter()
            .cloned()
            .map(PyConstraint)
            .collect()
    }
}
#[pymethods]
impl PyPrimitive {
    #[pyo3(signature=(*inputs))]
    fn abstract_eval(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<PyEvaluation> {
        let args = inputs
            .iter()
            .map(|x| Ok(x.cast::<PyValueType>()?.get().0.clone()))
            .collect::<PyResult<Vec<_>>>()?;
        self.inner
            .abstract_eval(&args)
            .map(PyEvaluation)
            .map_err(failure)
    }
}

#[pyclass(name = "SymbolicProgram", module = "rivet.autograd", frozen)]
struct PySymbolic {
    inner: SymbolicProgram,
    input: Tree,
    output: Tree,
}

#[pymethods]
impl PyProgram {
    fn jvp_compact(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.jvp_compact())
            .map(flat_program)
            .map_err(failure)
    }
    fn vjp_compact(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.vjp_compact())
            .map(flat_program)
            .map_err(failure)
    }
    #[pyo3(signature=(shapes,*,constraints=None,targets=None))]
    fn polymorphic(
        &self,
        py: Python<'_>,
        shapes: &Bound<'_, PyAny>,
        constraints: Option<Vec<PyRef<'_, PyConstraint>>>,
        targets: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<PySymbolic> {
        let patterns = shapes
            .try_iter()?
            .map(|v| shape(&v?))
            .collect::<PyResult<Vec<_>>>()?;
        let guards = constraints
            .unwrap_or_default()
            .iter()
            .map(|c| c.0.clone())
            .collect::<Vec<_>>();
        let mut overrides = std::collections::BTreeMap::new();
        if let Some(targets) = targets {
            for (id, dims) in targets.iter() {
                overrides.insert(id.extract::<usize>()?, shape(&dims)?);
            }
        }
        Ok(PySymbolic {
            inner: self
                .inner
                .polymorphic_with_targets(&patterns, &guards, &overrides)
                .map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}
impl PySymbolic {
    fn specs(&self, args: &Bound<'_, PyTuple>) -> PyResult<Vec<TensorSpec>> {
        let mut inputs = vec![];
        self.input.arguments(args.as_any(), &mut inputs, |v| {
            if let Ok(s) = v.cast::<PyTensorSpec>() {
                Ok(s.get().inner.clone())
            } else {
                Ok(TensorSpec::of(&v.cast::<PyTensor>()?.get().inner))
            }
        })?;
        Ok(inputs)
    }
}
#[pymethods]
impl PySymbolic {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }
    #[getter]
    fn values(&self) -> Vec<PyValueType> {
        self.inner
            .values()
            .iter()
            .cloned()
            .map(PyValueType)
            .collect()
    }
    #[getter]
    fn constraints(&self) -> Vec<PyConstraint> {
        self.inner
            .constraints()
            .iter()
            .cloned()
            .map(PyConstraint)
            .collect()
    }
    #[getter]
    fn output_types(&self) -> Vec<PyValueType> {
        self.inner
            .output_types()
            .into_iter()
            .map(PyValueType)
            .collect()
    }
    #[pyo3(signature=(*args))]
    fn bind(&self, args: &Bound<'_, PyTuple>) -> PyResult<ShapeBindings> {
        self.inner.bind(&self.specs(args)?).map_err(failure)
    }
    #[pyo3(signature=(*args))]
    fn memory_plan(&self, args: &Bound<'_, PyTuple>) -> PyResult<Vec<usize>> {
        self.inner.memory_plan(&self.specs(args)?).map_err(failure)
    }
    #[pyo3(signature=(*args))]
    fn specialize(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<PyProgram> {
        let inputs = self.specs(args)?;
        Ok(PyProgram {
            inner: py
                .detach(|| self.inner.specialize(&inputs))
                .map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut inputs = vec![];
        self.input.arguments(args.as_any(), &mut inputs, |v| {
            Ok(v.cast::<PyTensor>()?.get().inner.clone())
        })?;
        let outputs = py.detach(|| self.inner.run(&inputs)).map_err(failure)?;
        self.output.rebuild(py, &mut outputs.into_iter())
    }
}

fn flat_program(inner: rivet_core::ir::Program) -> PyProgram {
    let leaves = |n| Tree::Tuple((0..n).map(|_| Tree::Tensor).collect());
    PyProgram {
        input: leaves(inner.inputs().len()),
        output: leaves(inner.outputs().len()),
        inner,
    }
}
