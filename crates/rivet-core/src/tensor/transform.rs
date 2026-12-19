//! Scoped, thread-local state for composing tensor transformations.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::tensor::{
    ad::{JetRegistration, JetRule, JvpRegistration, JvpRule},
    ops::{Eager, PrimitiveInputs},
};
use crate::{
    Error, Result,
    ir::{Builder, IrRegistration, IrRule},
};

/// Process-wide identity of one invocation, independent of nesting depth.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TraceId(u64);

impl TraceId {
    fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(
            NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .expect("trace IDs exhausted"),
        )
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Labels a transformation scope. Entering a scope alone does not compute derivatives.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TransformKind {
    Jvp,
    Jet,
    Vjp,
    Vmap,
    Jit,
    Ir,
}

/// A snapshot of one invocation. Nested invocations of the same kind have distinct IDs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TransformFrame {
    pub id: TraceId,
    pub kind: TransformKind,
}

struct Entry {
    frame: TransformFrame,
    // Nonzero only during Taylor propagation.
    order: usize,
    batch_size: Option<usize>,
    next_ir_value: usize,
    builder: Option<Box<Builder>>,
}

thread_local! {
    static STACK: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

/// Synchronous transformation scopes local to the calling thread.
///
/// The callback runs without a borrow of the stack. Nested operations can query
/// or change the current scope. Child threads start with an empty context.
pub struct TransformContext {
    _private: (),
}

impl TransformContext {
    pub fn current() -> Option<TransformFrame> {
        STACK.with_borrow(|stack| stack.last().map(|e| e.frame))
    }

    pub(super) fn contains(id: TraceId) -> bool {
        STACK.with_borrow(|stack| stack.iter().rev().any(|e| e.frame.id == id))
    }

    pub fn depth() -> usize {
        STACK.with_borrow(Vec::len)
    }

    /// Run with a fresh frame and restore the previous context on return or unwind.
    pub fn scope<R>(kind: TransformKind, run: impl FnOnce() -> R) -> R {
        Self::enter(kind, 0, |_| run())
    }

    pub(super) fn jet<R>(order: usize, run: impl FnOnce(TransformFrame) -> R) -> R {
        debug_assert!(order > 0);
        Self::enter(TransformKind::Jet, order, run)
    }

    fn enter<R>(kind: TransformKind, order: usize, run: impl FnOnce(TransformFrame) -> R) -> R {
        let frame = TransformFrame {
            id: TraceId::fresh(),
            kind,
        };
        STACK.with_borrow_mut(|stack| {
            stack.push(Entry {
                frame,
                order,
                batch_size: None,
                next_ir_value: 0,
                builder: None,
            })
        });
        let _restore = Restore::Pop;
        run(frame)
    }

    pub(super) fn check_batch_size(size: usize) -> Result<()> {
        STACK.with_borrow_mut(|s| {
            let entry = s.last_mut().ok_or(Error::NoTransformScope)?;
            if *entry.batch_size.get_or_insert(size) != size {
                return Err(Error::InvalidArgument {
                    op: "vmap",
                    reason: "mapped axes must have the same size",
                });
            }
            Ok(())
        })
    }

    pub(crate) fn build_ir<R>(
        kind: TransformKind,
        builder: Builder,
        run: impl FnOnce(TransformFrame) -> Result<R>,
    ) -> Result<(R, Builder)> {
        debug_assert!(matches!(kind, TransformKind::Ir | TransformKind::Jit));
        Self::enter(kind, 0, |frame| {
            STACK.with_borrow_mut(|s| {
                s.last_mut().expect("active IR").builder = Some(Box::new(builder))
            });
            let result = run(frame)?;
            let builder = STACK
                .with_borrow_mut(|s| s.last_mut().and_then(|e| e.builder.take()))
                .ok_or(Error::UnresolvedTracer(frame.id))?;
            Ok((result, *builder))
        })
    }

    pub(crate) fn with_builder<R>(
        frame: TransformFrame,
        run: impl FnOnce(&mut Builder) -> Result<R>,
    ) -> Result<R> {
        STACK.with_borrow_mut(|s| {
            let b = s
                .last_mut()
                .filter(|e| e.frame == frame)
                .and_then(|e| e.builder.as_deref_mut())
                .ok_or(Error::UnresolvedTracer(frame.id))?;
            run(b)
        })
    }

    pub(crate) fn is_region() -> bool {
        STACK.with_borrow(|s| {
            s.last()
                .and_then(|e| e.builder.as_deref())
                .is_some_and(|b| b.region)
        })
    }

    pub(crate) fn has_builder() -> bool {
        STACK.with_borrow(|s| s.last().is_some_and(|e| e.builder.is_some()))
    }

    pub(crate) fn forbids_effects() -> bool {
        STACK.with_borrow(|s| {
            s.iter()
                .any(|e| e.builder.is_some() || e.frame.kind == TransformKind::Vmap)
        })
    }

    // Values are local to a single invocation. A nested trace has its own numbering.
    pub(super) fn new_ir_value() -> crate::Result<(TransformFrame, usize)> {
        STACK.with_borrow_mut(|stack| {
            let entry = stack.last_mut().ok_or(crate::Error::NoTransformScope)?;
            if !matches!(entry.frame.kind, TransformKind::Ir | TransformKind::Jit) {
                return Err(crate::Error::InvalidArgument {
                    op: "abstract_tracer",
                    reason: "expected an active IR scope or JIT scope",
                });
            }
            let value = entry.next_ir_value;
            entry.next_ir_value = value
                .checked_add(1)
                .ok_or(crate::Error::StorageOutOfBounds)?;
            Ok((entry.frame, value))
        })
    }

    pub(super) fn staging() -> bool {
        STACK.with_borrow(|s| {
            s.iter().any(|e| {
                matches!(
                    e.frame.kind,
                    TransformKind::Vmap | TransformKind::Jit | TransformKind::Ir
                )
            })
        })
    }

    pub(super) fn active_jet() -> Option<(TransformFrame, usize)> {
        STACK.with_borrow(|s| {
            s.iter()
                .rev()
                .find(|e| {
                    e.builder.is_some()
                        || !matches!(e.frame.kind, TransformKind::Vmap | TransformKind::Jit)
                })
                .filter(|e| e.order > 0)
                .map(|e| (e.frame, e.order))
        })
    }

    pub(super) fn jet_order() -> usize {
        STACK.with_borrow(|stack| stack.last().map_or(0, |e| e.order))
    }

    /// Temporarily hide the innermost frame, for example while evaluating a
    /// rule's constituent operations. At the top level this simply runs the callback.
    pub fn with_parent<R>(run: impl FnOnce() -> R) -> R {
        let _restore = STACK
            .with_borrow_mut(Vec::pop)
            .map(|entry| Restore::Push(Some(entry)));
        run()
    }
}

// Guards never escape the synchronous callback boundary, so restoration is LIFO.
enum Restore {
    Pop,
    Push(Option<Entry>),
}

impl Drop for Restore {
    fn drop(&mut self) {
        STACK.with_borrow_mut(|stack| match self {
            Self::Pop => {
                stack.pop();
            }
            Self::Push(frame) => stack.push(frame.take().expect("hidden frame")),
        });
    }
}
/// A typed operation can also be staged while computing a primal whose
/// derivative is zero. Keep the IR contract independent of differentiation.
pub(crate) trait Stage<I, P>: Eager<I, P> {
    fn stage(self, inputs: I, params: P, frame: TransformFrame) -> Result<Self::Output>;
}
impl<Op, I, P> Stage<I, P> for Op
where
    Op: Eager<I, P> + IrRegistration,
    Op::Ir: IrRule<Op, I, P>,
{
    fn stage(self, inputs: I, params: P, frame: TransformFrame) -> Result<Self::Output> {
        Op::Ir::apply_ir(self, inputs, params, frame)
    }
}

#[cold]
pub(crate) fn dispatch<Op, I, P>(op: Op, inputs: I, params: P) -> Result<Op::Output>
where
    Op: Stage<I, P> + super::batch::BatchRule<I, P> + JvpRegistration + JetRegistration,
    Op::Jet: JetRule<Op, I, P>,
    Op::Rule: JvpRule<Op, I, P>,
    I: PrimitiveInputs,
{
    let frame = TransformContext::current().ok_or(Error::NoTransformScope)?;
    if inputs.check(Some(frame))? || TransformContext::is_region() {
        use crate::TransformKind::*;
        match frame.kind {
            Jet => Op::Jet::apply_jet(op, inputs, params, frame, TransformContext::jet_order()),
            Jvp | Vjp => Op::Rule::apply(op, inputs, params, frame),
            // A manual staging scope provides abstract metadata but owns no builder.
            Ir | Jit if !TransformContext::has_builder() => Err(Error::UnresolvedTracer(frame.id)),
            Ir | Jit => op.stage(inputs, params, frame),
            Vmap => op.apply_batch(inputs, params),
        }
    } else {
        // A closure may capture an outer tracer without using an inner input.
        TransformContext::with_parent(|| dispatch(op, inputs, params))
    }
}
