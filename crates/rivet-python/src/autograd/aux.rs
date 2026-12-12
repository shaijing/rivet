//! Auxiliary results use the parameter-tree syntax but discard all history.
use super::tree::Tree;
use pyo3::prelude::*;
use rivet_core::{Tensor, autograd::DetachAux};

pub(super) struct Aux {
    tree: Tree,
    values: Vec<Tensor>,
}

impl DetachAux for Aux {
    fn detach_aux(self) -> Self {
        Self {
            tree: self.tree,
            values: self.values.detach_aux(),
        }
    }
}

impl Aux {
    pub(super) fn parse(
        obj: &Bound<'_, PyAny>,
        parents: &mut Vec<*mut pyo3::ffi::PyObject>,
    ) -> PyResult<Self> {
        let mut values = Vec::new();
        let tree = Tree::parse(obj, &mut values, parents, true)?;
        Ok(Self { tree, values })
    }

    pub(super) fn into_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.tree.rebuild(py, &mut self.values.into_iter())
    }
}
