//! Make the Python handle the owner of all callback references captured by
//! its top-level transform. Rust graph nodes borrow those references via Weak.
//! An in-flight apply owns the handle through Arc, including after apply_once.
use super::Structure;
use crate::autograd::tree::Tree;
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::PyRuntimeError,
    prelude::*,
};
use rivet_core::Tensor;
use std::{
    cell::RefCell,
    mem::DropGuard,
    ops::Deref,
    sync::{Arc, OnceLock, Weak},
};

pub(super) struct Binding {
    pub derivative: Py<PyAny>,
    pub output: OnceLock<Structure>,
    pub residual: OnceLock<Tree>,
}

impl Binding {
    pub(super) fn new(derivative: Py<PyAny>) -> Arc<Self> {
        Arc::new(Self {
            derivative,
            output: OnceLock::new(),
            residual: OnceLock::new(),
        })
    }
}

pub(super) enum Link {
    Owned(Arc<Binding>),
    Scoped(Weak<Binding>),
}
impl Link {
    pub(super) fn get(&self) -> PyResult<Arc<Binding>> {
        match self {
            Self::Owned(p) => Ok(p.clone()),
            Self::Scoped(p) => p
                .upgrade()
                .ok_or_else(|| PyRuntimeError::new_err("custom rule escaped its owning trace")),
        }
    }
}

struct Frame {
    sample: Tensor,
    layer: OnceLock<Option<u64>>,
    owners: Owners,
}

thread_local! {
    static ACTIVE:RefCell<Option<Frame>>=const{RefCell::new(None)};
}

fn top_layer(t: &Tensor) -> Option<u64> {
    let graph = t.graph().ok()?;
    let root = graph.roots()[0];
    let node = graph.nodes().iter().find(|n| n.id == root)?;
    (node.layer != 0 && node.parent_layer == 0).then_some(node.layer)
}

pub(super) fn link(binding: &Arc<Binding>, inputs: &[Tensor]) -> Link {
    ACTIVE.with_borrow_mut(|frame| {
        if let Some(frame) = frame
            && let Some(id) = *frame.layer.get_or_init(|| top_layer(&frame.sample))
            && inputs.iter().any(|t| {
                t.requires_grad() && (t.id() == frame.sample.id() || top_layer(t) == Some(id))
            })
        {
            frame.owners.0.push(binding.clone());
            return Link::Scoped(Arc::downgrade(binding));
        }
        // Persistent leaves and nested transforms can have multiple owners.
        // Their callbacks must outlive projections into any enclosing trace.
        Link::Owned(binding.clone())
    })
}

#[derive(Default)]
pub(in crate::autograd) struct Owners(Vec<Arc<Binding>>);
impl Owners {
    pub(in crate::autograd) fn capture<T>(
        &mut self,
        inputs: &[Tensor],
        f: impl FnOnce() -> T,
    ) -> T {
        let frame = inputs.iter().find(|x| x.requires_grad()).map(|t| Frame {
            sample: t.clone(),
            layer: OnceLock::new(),
            owners: Self::default(),
        });
        let _restore = DropGuard::new(ACTIVE.replace(frame), |old| {
            ACTIVE.replace(old);
        });
        let answer = f();
        if let Some(frame) = ACTIVE.take() {
            self.0.extend(frame.owners.0)
        }
        answer
    }
    pub(in crate::autograd) fn retain<T>(mut self, item: T) -> Retained<T> {
        // An unused or failed custom operation has no remaining graph links.
        self.0.retain(|item| Arc::weak_count(item) > 0);
        Retained { item, owners: self }
    }
}

pub(in crate::autograd) struct Retained<T> {
    item: T,
    owners: Owners,
}

impl<T> Deref for Retained<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.item
    }
}
impl<T> Retained<T> {
    pub(in crate::autograd) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        for owner in &self.owners.0 {
            visit.call(&owner.derivative)?;
            if let Some(tree) = owner.residual.get() {
                tree.traverse(visit)?
            }
            if let Some(output) = owner.output.get() {
                output.tree.traverse(visit)?
            }
        }
        Ok(())
    }
}
