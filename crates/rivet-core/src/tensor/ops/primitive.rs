//! Logical call boundaries precede validation and device selection.
use super::{OpFamily, OpId, OpKind, OpSchema};
use std::cell::{Cell, RefCell};

/// Backend-independent operation declared once by define_ops!.
#[derive(Clone, Copy, Debug)]
pub struct Primitive {
    pub id: OpId,
    pub name: &'static str,
    /// Alternate lookup keys sharing this definition and execution binding.
    pub aliases: &'static [&'static str],
    pub family: OpFamily,
    pub kind: OpKind,
    pub schema: OpSchema,
    pub method: &'static str,
    pub(crate) infer_fn: super::infer::InferFn,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CALLS: RefCell<Vec<OpId>> = const { RefCell::new(Vec::new()) };
}

/// Suspend recording while a primitive runs its implementation.
#[must_use]
pub(crate) struct Scope(bool);

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if self.0 {
            ACTIVE.set(true);
        }
    }
}

impl Primitive {
    #[inline]
    pub(crate) fn enter(&self) -> Scope {
        if !ACTIVE.get() {
            return Scope(false);
        }
        CALLS.with_borrow_mut(|calls| calls.push(self.id));
        ACTIVE.set(false);
        Scope(true)
    }
}

struct Recording {
    active: bool,
    calls: Vec<OpId>,
}

impl Drop for Recording {
    fn drop(&mut self) {
        CALLS.set(std::mem::take(&mut self.calls));
        ACTIVE.set(self.active);
    }
}

impl Primitive {
    /// Run eagerly and collect attempted top-level primitive calls on this thread.
    /// Nested recordings are isolated. No tensor data or generator state is retained.
    pub fn record<R>(run: impl FnOnce() -> R) -> (R, Vec<OpId>) {
        let _outer = Recording {
            active: ACTIVE.replace(true),
            calls: CALLS.take(),
        };
        (run(), CALLS.take())
    }
}
