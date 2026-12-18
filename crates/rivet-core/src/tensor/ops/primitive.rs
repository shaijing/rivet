//! Logical calls bind typed operands before device selection.
use super::{OpFamily, OpId, OpKind, OpSchema};
use crate::Result;
use std::cell::{Cell, RefCell};

/// Backend-independent operation declared once by define_ops!.
#[derive(Clone, Copy, Debug)]
pub struct Primitive {
    pub id: OpId,
    pub name: &'static str,
    /// Alternate lookup keys sharing this definition.
    pub aliases: &'static [&'static str],
    pub family: OpFamily,
    pub kind: OpKind,
    pub schema: OpSchema,
    pub method: &'static str,
    pub(crate) signature: Option<crate::KernelSignature>,
    pub(crate) infer_fn: super::infer::InferFn,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CALLS: RefCell<Vec<OpId>> = const { RefCell::new(Vec::new()) };
}

/// Identifies a logical operation independently of its argument representation.
pub trait PrimitiveId {
    fn id(&self) -> OpId;
}

/// A typed execution contract. Inputs and parameters retain their native
/// borrows, including mutable generators and exclusive destinations.
pub trait PrimitiveOp<I, P>: PrimitiveId {
    type Output;

    /// Implementation invoked by [`bind`] after transform dispatch.
    fn eager(self, inputs: I, params: P) -> Result<Self::Output>;
}

/// Single dispatch point for typed primitive calls.
#[inline]
pub fn bind<I, P, Op: PrimitiveOp<I, P>>(op: Op, inputs: I, params: P) -> Result<Op::Output> {
    if !ACTIVE.get() {
        return op.eager(inputs, params);
    }
    process(op, inputs, params)
}

// An eager implementation may call other public methods. Only its outer
// logical call belongs to this recording, including on error or unwind.
#[cold]
fn process<I, P, Op: PrimitiveOp<I, P>>(op: Op, inputs: I, params: P) -> Result<Op::Output> {
    struct Resume;
    impl Drop for Resume {
        fn drop(&mut self) {
            ACTIVE.set(true);
        }
    }
    ACTIVE.set(false);
    let _resume = Resume;
    CALLS.with_borrow_mut(|calls| calls.push(op.id()));
    op.eager(inputs, params)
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
    /// Whether this operation declares a backend kernel.
    pub const fn uses_kernel_dispatch(&self) -> bool {
        self.signature.is_some()
    }

    pub(crate) const fn accepts_signature(&self, signature: crate::KernelSignature) -> bool {
        matches!(self.signature, Some(expected) if expected as usize == signature as usize)
    }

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
