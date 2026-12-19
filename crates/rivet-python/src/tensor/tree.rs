//! Tensor-leaf trees for loop regions and nested transform outputs.

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};

use rivet_core::Tensor;

use crate::tensor::PyTensor;

#[derive(Clone, PartialEq)]
pub(super) enum Tree {
    Leaf,
    Tuple(Vec<Tree>),
    List(Vec<Tree>),
    Dict(Vec<(String, Tree)>),
    None,
}

impl Tree {
    pub(super) fn read(x: &Bound<'_, PyAny>) -> PyResult<(Self, Vec<Tensor>)> {
        let mut values = Vec::new();
        let tree = Self::flatten(x, &mut values, &mut Vec::new())?;
        Ok((tree, values))
    }

    fn flatten(
        x: &Bound<'_, PyAny>,
        leaves: &mut Vec<Tensor>,
        parents: &mut Vec<usize>,
    ) -> PyResult<Self> {
        if let Ok(t) = x.extract::<PyRef<'_, PyTensor>>() {
            leaves.push(t.inner.clone());
            return Ok(Self::Leaf);
        }
        if x.is_none() {
            return Ok(Self::None);
        }
        let addr = x.as_ptr() as usize;
        if parents.contains(&addr) {
            return Err(PyValueError::new_err("cyclic tensor container"));
        }
        parents.push(addr);
        let tree = if let Ok(items) = x.cast::<PyDict>() {
            // Canonicalize key order so Python insertion order cannot swap carry lanes.
            let mut kv = items
                .iter()
                .map(|(k, v)| Ok((k.extract::<String>()?, v)))
                .collect::<PyResult<Vec<_>>>()?;
            kv.sort_unstable_by(|l, r| l.0.cmp(&r.0));
            Self::Dict(
                kv.into_iter()
                    .map(|(key, v)| Ok((key, Self::flatten(&v, leaves, parents)?)))
                    .collect::<PyResult<_>>()?,
            )
        } else if x.is_instance_of::<PyTuple>() || x.is_instance_of::<PyList>() {
            let items = x
                .try_iter()?
                .map(|v| Self::flatten(&v?, leaves, parents))
                .collect::<PyResult<_>>()?;
            if x.is_instance_of::<PyTuple>() {
                Self::Tuple(items)
            } else {
                Self::List(items)
            }
        } else {
            return Err(PyTypeError::new_err(
                "expected a tensor tree of tensors, tuples, lists, string-keyed dicts or None",
            ));
        };
        parents.pop();
        Ok(tree)
    }

    pub(super) fn values(&self, x: &Bound<'_, PyAny>) -> PyResult<Vec<Tensor>> {
        let (tree, values) = Self::read(x)?;
        if tree != *self {
            return Err(PyValueError::new_err(
                "loop carry structure must match init",
            ));
        }
        Ok(values)
    }

    pub(super) fn pack(&self, py: Python<'_>, xs: &[Tensor]) -> PyResult<Py<PyAny>> {
        self.pack_items(py, xs.iter().cloned().map(PyTensor::from))
    }

    pub(super) fn pack_items<'py, T: IntoPyObject<'py>>(
        &self,
        py: Python<'py>,
        mut it: impl Iterator<Item = T>,
    ) -> PyResult<Py<PyAny>> {
        let out = self.build(py, &mut it)?;
        if it.next().is_some() {
            return Err(PyValueError::new_err("too many tensor leaves"));
        }
        Ok(out)
    }

    fn build<'py, T: IntoPyObject<'py>>(
        &self,
        py: Python<'py>,
        it: &mut impl Iterator<Item = T>,
    ) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        match self {
            Self::Leaf => it
                .next()
                .ok_or_else(|| PyValueError::new_err("missing tensor leaf"))?
                .into_py_any(py),
            Self::None => Ok(py.None()),
            Self::Tuple(items) | Self::List(items) => {
                let values = items
                    .iter()
                    .map(|item| item.build(py, it))
                    .collect::<PyResult<Vec<_>>>()?;
                if matches!(self, Self::Tuple(_)) {
                    Ok(PyTuple::new(py, values)?.into_any().unbind())
                } else {
                    Ok(PyList::new(py, values)?.into_any().unbind())
                }
            }
            Self::Dict(items) => {
                let dict = PyDict::new(py);
                for (key, item) in items {
                    dict.set_item(key, item.build(py, it)?)?;
                }
                Ok(dict.into_any().unbind())
            }
        }
    }
}
