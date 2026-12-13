//! Python tree snapshots retain static configuration, structure and custom
//! node callbacks. Tensor data is passed separately in leaf order.
mod registry;
use crate::tensor::PyTensor;
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use registry::Registration;
use rivet_core::{Tensor, autograd::PyTreeNode};
use std::collections::HashMap;

pub(super) fn register_nodes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    registry::install(m)
}

pub(super) enum Tree {
    Tensor,
    Static(Py<PyAny>),
    Custom(PyTreeNode<Registration, Py<PyAny>, Self>),
    Tuple(Vec<Self>),
    List(Vec<Self>),
    Dict {
        ordered: bool,
        items: Vec<(String, Self)>,
    },
}

fn ordered_dict(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(obj.is_instance_of::<PyDict>()
        && !obj.is_exact_instance_of::<PyDict>()
        && obj
            .get_type()
            .is(&obj.py().import("collections")?.getattr("OrderedDict")?))
}

fn mapping(py: Python<'_>, ordered: bool) -> PyResult<Bound<'_, PyAny>> {
    if ordered {
        py.import("collections")?.getattr("OrderedDict")?.call0()
    } else {
        Ok(PyDict::new(py).into_any())
    }
}

fn configuration(value: &Bound<'_, PyAny>) -> bool {
    value.is_none()
        || value.is_exact_instance_of::<super::ir::PyPrimitiveId>()
        || value.is_exact_instance_of::<crate::random::PyRandomKey>()
        || value.is_exact_instance_of::<PyBool>()
        || value.is_exact_instance_of::<PyInt>()
        || value.is_exact_instance_of::<PyFloat>()
        || value.is_exact_instance_of::<PyString>()
}

impl Tree {
    pub(super) fn leaf_count(&self) -> usize {
        match self {
            Self::Tensor => 1,
            Self::Static(_) => 0,
            Self::Tuple(items) | Self::List(items) => items.iter().map(Self::leaf_count).sum(),
            Self::Dict { items, .. } => items.iter().map(|(_, t)| t.leaf_count()).sum(),
            Self::Custom(node) => node.children.iter().map(Self::leaf_count).sum(),
        }
    }

    pub(super) fn empty_container(&self) -> bool {
        match self {
            Self::Tensor | Self::Static(_) => false,
            Self::Tuple(children) | Self::List(children) => {
                children.iter().all(Self::empty_container)
            }
            Self::Dict { items, .. } => items.iter().all(|(_, v)| v.empty_container()),
            Self::Custom(node) => node.children.iter().all(Self::empty_container),
        }
    }

    pub(super) fn extract(
        value: &Bound<'_, PyAny>,
        leaves: &mut Vec<Tensor>,
        parents: &mut Vec<*mut pyo3::ffi::PyObject>,
    ) -> PyResult<Self> {
        Self::parse(value, leaves, parents, false)
    }

    pub(super) fn primal(value: &Bound<'_, PyAny>, leaves: &mut Vec<Tensor>) -> PyResult<Self> {
        Self::parse(value, leaves, &mut Vec::new(), true)
    }

    pub(super) fn parse(
        value: &Bound<'_, PyAny>,
        leaves: &mut Vec<Tensor>,
        parents: &mut Vec<*mut pyo3::ffi::PyObject>,
        allow_static: bool,
    ) -> PyResult<Self> {
        Self::parse_with(value, leaves, parents, allow_static, &mut |item| {
            Ok(item.cast::<PyTensor>().ok().map(|t| t.get().inner.clone()))
        })
    }

    // The leaf converter recognizes ordinary tensors, abstract signatures
    // or traced expressions. All three use the same container traversal.
    pub(super) fn parse_with<T>(
        value: &Bound<'_, PyAny>,
        leaves: &mut Vec<T>,
        parents: &mut Vec<*mut pyo3::ffi::PyObject>,
        allow_static: bool,
        convert: &mut impl FnMut(&Bound<'_, PyAny>) -> PyResult<Option<T>>,
    ) -> PyResult<Self> {
        if let Some(leaf) = convert(value)? {
            leaves.push(leaf);
            return Ok(Self::Tensor);
        }
        // A structured gradient uses None for static fields. Preserve
        // those holes when the gradient is itself the output of a VJP.
        if (allow_static && configuration(value)) || (!parents.is_empty() && value.is_none()) {
            return Ok(Self::Static(value.clone().unbind()));
        }
        if parents.len() >= 64 || parents.contains(&value.as_ptr()) {
            return Err(PyValueError::new_err(
                "tensor tree must be acyclic and nested at most 64 containers deep",
            ));
        }
        parents.push(value.as_ptr());
        let mut child =
            |v: Bound<'_, PyAny>| Self::parse_with(&v, leaves, parents, allow_static, convert);
        let tree = if let Ok(items) = value.cast_exact::<PyTuple>() {
            Self::Tuple(items.iter().map(child).collect::<PyResult<_>>()?)
        } else if let Ok(items) = value.cast_exact::<PyList>() {
            Self::List(items.iter().map(child).collect::<PyResult<_>>()?)
        } else if value.is_exact_instance_of::<PyDict>() || ordered_dict(value)? {
            let mut items = Vec::with_capacity(value.len()?);
            // OrderedDict.move_to_end changes iteration order without changing
            // the underlying PyDict table. Iterate through the Python protocol.
            for key in value.try_iter()? {
                let key = key?;
                let name = key.cast_exact::<PyString>().map_err(|_| {
                    PyTypeError::new_err("tensor tree dictionary keys must be strings")
                })?;
                items.push((name.to_str()?.to_owned(), child(value.get_item(&key)?)?));
            }
            Self::Dict {
                ordered: !value.is_exact_instance_of::<PyDict>(),
                items,
            }
        } else if let Some(registration) = Registration::lookup(value)? {
            let (children, metadata) = registration.flatten(value, None)?;
            let items = children.iter().map(child).collect::<PyResult<_>>()?;
            Self::Custom(PyTreeNode::new(registration, metadata, items))
        } else {
            return Err(PyTypeError::new_err(if allow_static {
                "expected Tensor, scalar configuration, tuple, list, dict or OrderedDict"
            } else {
                "vjp output requires Tensor leaves or None placeholders in tuple, list, dict or OrderedDict"
            }));
        };
        parents.pop();
        Ok(tree)
    }

    // Copy a traced signature without calling user code or consulting
    // the current registry. Derivative slots clear only static children,
    // preserving the metadata needed to reconstruct a registered node.
    pub(super) fn copy(&self, py: Python<'_>, keep_config: bool) -> Self {
        let child = |item: &Self| item.copy(py, keep_config);
        match self {
            Self::Tensor => Self::Tensor,
            Self::Static(value) => Self::Static(if keep_config {
                value.clone_ref(py)
            } else {
                py.None()
            }),
            Self::Tuple(items) => Self::Tuple(items.iter().map(child).collect()),
            Self::List(items) => Self::List(items.iter().map(child).collect()),
            Self::Dict { ordered, items } => Self::Dict {
                ordered: *ordered,
                items: items.iter().map(|(k, v)| (k.clone(), child(v))).collect(),
            },
            Self::Custom(node) => Self::Custom(PyTreeNode::new(
                node.key.copy(py),
                node.metadata.clone_ref(py),
                node.children.iter().map(child).collect(),
            )),
        }
    }

    pub(super) fn map(
        &self,
        py: Python<'_>,
        keep_config: bool,
        next: &mut impl FnMut() -> PyResult<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match self {
            Self::Tensor => next(),
            Self::Static(v) => Ok(if keep_config {
                v.clone_ref(py)
            } else {
                py.None()
            }),
            Self::Tuple(items) | Self::List(items) => {
                let children = items
                    .iter()
                    .map(|v| v.map(py, keep_config, next))
                    .collect::<PyResult<Vec<_>>>()?;
                if matches!(self, Self::Tuple(_)) {
                    Ok(PyTuple::new(py, children)?.into_any().unbind())
                } else {
                    Ok(PyList::new(py, children)?.into_any().unbind())
                }
            }
            Self::Custom(node) => {
                let children = node
                    .children
                    .iter()
                    .map(|v| v.map(py, keep_config, next))
                    .collect::<PyResult<Vec<_>>>()?;
                node.key.rebuild(py, &node.metadata, children)
            }
            Self::Dict { ordered, items } => {
                let dict = mapping(py, *ordered)?;
                for (key, item) in items {
                    dict.set_item(key, item.map(py, keep_config, next)?)?;
                }
                Ok(dict.unbind())
            }
        }
    }

    pub(super) fn rebuild(
        &self,
        py: Python<'_>,
        values: &mut impl Iterator<Item = Tensor>,
    ) -> PyResult<Py<PyAny>> {
        self.map(py, true, &mut || wrap_next(py, values))
    }

    pub(super) fn derivatives(&self, py: Python<'_>, values: Vec<Tensor>) -> PyResult<Py<PyAny>> {
        let mut leaves = values.into_iter();
        let result = self.map(py, false, &mut || wrap_next(py, &mut leaves))?;
        if leaves.len() != 0 {
            return Err(PyValueError::new_err("extra tensor leaves"));
        }
        Ok(result)
    }

    pub(super) fn seeds(&self, seed: &Bound<'_, PyAny>, leaves: &mut Vec<Tensor>) -> PyResult<()> {
        self.seeds_with(seed, leaves, |v| {
            Ok(v.cast::<PyTensor>()?.get().inner.clone())
        })
    }

    // Both dense and symbolic derivatives follow the primal traversal,
    // even if the seed mapping was inserted in a different order.
    pub(super) fn seeds_with<T>(
        &self,
        seed: &Bound<'_, PyAny>,
        leaves: &mut Vec<T>,
        convert: fn(&Bound<'_, PyAny>) -> PyResult<T>,
    ) -> PyResult<()> {
        self.collect_leaves::<T, false>(seed, leaves, convert)
    }

    pub(super) fn arguments<T>(
        &self,
        value: &Bound<'_, PyAny>,
        leaves: &mut Vec<T>,
        convert: fn(&Bound<'_, PyAny>) -> PyResult<T>,
    ) -> PyResult<()> {
        self.collect_leaves::<T, true>(value, leaves, convert)
    }

    fn collect_leaves<T, const PRIMAL: bool>(
        &self,
        value: &Bound<'_, PyAny>,
        leaves: &mut Vec<T>,
        convert: fn(&Bound<'_, PyAny>) -> PyResult<T>,
    ) -> PyResult<()> {
        let kind = if PRIMAL { "argument" } else { "seed" };
        match self {
            Self::Tensor => leaves.push(convert(value)?),
            Self::Static(expected) if PRIMAL => {
                let expected = expected.bind(value.py());
                // Python numeric equality conflates bool, int, float and
                // signed zeros. These can choose distinct traced branches.
                let matches = if !expected.get_type().is(value.get_type()) {
                    false
                } else if let Ok(x) = expected.cast_exact::<PyFloat>() {
                    x.value().to_bits() == value.cast_exact::<PyFloat>()?.value().to_bits()
                } else {
                    expected.eq(value)?
                };
                if !matches {
                    return Err(PyValueError::new_err(
                        "static argument must match traced type and value",
                    ));
                }
            }
            Self::Static(_) if value.is_none() => (),
            Self::Static(_) => {
                return Err(PyTypeError::new_err(
                    "a static parameter requires a None tangent",
                ));
            }
            Self::Tuple(items) => Self::sequence_leaves::<T, PRIMAL>(
                items,
                value.cast_exact::<PyTuple>()?.iter(),
                leaves,
                convert,
            )?,
            Self::List(items) => Self::sequence_leaves::<T, PRIMAL>(
                items,
                value.cast_exact::<PyList>()?.iter(),
                leaves,
                convert,
            )?,
            Self::Custom(node) => {
                let (children, _) = node.key.flatten(value, Some(&node.metadata))?;
                Self::sequence_leaves::<T, PRIMAL>(
                    &node.children,
                    children.iter(),
                    leaves,
                    convert,
                )?
            }
            Self::Dict { ordered, items } => {
                if *ordered != ordered_dict(value)? {
                    return Err(PyTypeError::new_err(format!(
                        "{kind} mapping type must match the tensor tree"
                    )));
                }
                let dict = value.cast::<PyDict>()?;
                if dict.len() != items.len() {
                    return Err(PyValueError::new_err(format!(
                        "{kind} keys must match the tensor tree"
                    )));
                }
                for (key, item) in items {
                    let v = dict.get_item(key)?.ok_or_else(|| {
                        PyValueError::new_err(format!("{kind} missing key {key:?}"))
                    })?;
                    item.collect_leaves::<T, PRIMAL>(&v, leaves, convert)?;
                }
            }
        }
        Ok(())
    }

    fn sequence_leaves<'py, T, const PRIMAL: bool>(
        items: &[Self],
        values: impl ExactSizeIterator<Item = Bound<'py, PyAny>>,
        leaves: &mut Vec<T>,
        convert: fn(&Bound<'_, PyAny>) -> PyResult<T>,
    ) -> PyResult<()> {
        if items.len() != values.len() {
            let kind = if PRIMAL { "argument" } else { "seed" };
            return Err(PyValueError::new_err(format!(
                "{kind} expected {} entries, got {}",
                items.len(),
                values.len()
            )));
        }
        for (item, value) in items.iter().zip(values) {
            item.collect_leaves::<T, PRIMAL>(&value, leaves, convert)?;
        }
        Ok(())
    }

    // A custom callback can hold a reference to its spec. Expose those
    // edges to Python's cyclic GC without invoking Python during traversal.
    pub(super) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self {
            Self::Tensor => Ok(()),
            Self::Static(value) => visit.call(value),
            Self::Tuple(items) | Self::List(items) => {
                items.iter().try_for_each(|v| v.traverse(visit))
            }
            Self::Dict { items, .. } => items.iter().try_for_each(|(_, v)| v.traverse(visit)),
            Self::Custom(node) => {
                node.key.traverse(visit)?;
                visit.call(&node.metadata)?;
                node.children.iter().try_for_each(|v| v.traverse(visit))
            }
        }
    }

    pub(super) fn seed_error(
        &self,
        mut error: rivet_core::Error,
        expected: &[rivet_core::autograd::TensorSpec],
        values: &[Tensor],
    ) -> PyErr {
        if let rivet_core::Error::Autograd(e) = &mut error {
            e.annotate_seed(expected, values, || {
                let mut paths = Vec::new();
                self.paths("$", &mut paths);
                paths
            });
        }
        crate::error::to_py_err(error)
    }

    pub(super) fn paths(&self, path: &str, paths: &mut Vec<String>) {
        match self {
            Self::Tensor => paths.push(path.to_owned()),
            Self::Static(_) => (),
            Self::Tuple(items)
            | Self::List(items)
            | Self::Custom(PyTreeNode {
                children: items, ..
            }) => {
                for (i, t) in items.iter().enumerate() {
                    t.paths(&format!("{path}[{i}]"), paths);
                }
            }
            Self::Dict { items, .. } => {
                for (key, t) in items {
                    t.paths(&format!("{path}[{key:?}]"), paths);
                }
            }
        }
    }
}

fn wrap_next(py: Python<'_>, values: &mut impl Iterator<Item = Tensor>) -> PyResult<Py<PyAny>> {
    let t = values
        .next()
        .ok_or_else(|| PyValueError::new_err("missing tensor leaf"))?;
    Ok(Py::new(py, PyTensor::from(t))?.into_any())
}

/// Structure, leaf paths and original alias positions without Tensor values.
#[pyclass(name = "TreeSpec", module = "rivet.autograd", frozen)]
pub(super) struct PyTreeSpec {
    tree: Tree,
    aliases: Vec<usize>,
}

#[pymethods]
impl PyTreeSpec {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.tree.traverse(&visit)
    }

    #[getter]
    fn paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut paths = Vec::with_capacity(self.aliases.len());
        self.tree.paths("$", &mut paths);
        PyTuple::new(py, paths)
    }

    #[getter]
    fn aliases<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.aliases.iter().copied())
    }

    #[pyo3(signature=(leaves))]
    fn unflatten(&self, py: Python<'_>, leaves: Vec<Py<PyTensor>>) -> PyResult<Py<PyAny>> {
        self.restore(py, leaves, true)
    }

    fn _gradients(&self, py: Python<'_>, leaves: Vec<Py<PyTensor>>) -> PyResult<Py<PyAny>> {
        self.restore(py, leaves, false)
    }
}

impl PyTreeSpec {
    fn restore(
        &self,
        py: Python<'_>,
        leaves: Vec<Py<PyTensor>>,
        config: bool,
    ) -> PyResult<Py<PyAny>> {
        if leaves.len() != self.aliases.len() {
            return Err(PyValueError::new_err(format!(
                "expected {} tensor leaves, got {}",
                self.aliases.len(),
                leaves.len()
            )));
        }
        let mut it = leaves.into_iter();
        self.tree.map(py, config, &mut || {
            Ok(it.next().expect("validated tensor count").into_any())
        })
    }
}

/// Flatten a tensor tree in traversal order, preserving scalar configuration.
#[pyfunction]
pub(super) fn tree_flatten(
    py: Python<'_>,
    tree: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Py<PyTensor>>, PyTreeSpec)> {
    let mut values = Vec::new();
    let tree = Tree::primal(tree, &mut values)?;
    let mut first = HashMap::with_capacity(values.len());
    let mut aliases = Vec::with_capacity(values.len());
    let mut leaves: Vec<Py<PyTensor>> = Vec::with_capacity(values.len());
    for (i, t) in values.into_iter().enumerate() {
        let index = *first.entry(t.id()).or_insert(i);
        aliases.push(index);
        leaves.push(if index == i {
            Py::new(py, PyTensor::from(t))?
        } else {
            leaves[index].clone_ref(py)
        });
    }
    Ok((leaves, PyTreeSpec { tree, aliases }))
}
