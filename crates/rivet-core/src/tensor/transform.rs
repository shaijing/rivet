//! Scoped, thread-local state for composing tensor transformations.
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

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

#[derive(Clone, Copy)]
struct Entry {
    frame: TransformFrame,
    // Nonzero only during Taylor propagation.
    order: usize,
    next_ir_value: usize,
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
                next_ir_value: 0,
            })
        });
        let _restore = Restore::Pop;
        run(frame)
    }

    // Values are local to a single invocation. A nested trace has its own numbering.
    pub(super) fn new_ir_value() -> crate::Result<(TransformFrame, usize)> {
        STACK.with_borrow_mut(|stack| {
            let entry = stack.last_mut().ok_or(crate::Error::NoTransformScope)?;
            if entry.frame.kind != TransformKind::Ir {
                return Err(crate::Error::InvalidArgument {
                    op: "abstract_tracer",
                    reason: "expected an active IR scope",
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
                .find(|e| !matches!(e.frame.kind, TransformKind::Vmap | TransformKind::Jit))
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
        let _restore = STACK.with_borrow_mut(Vec::pop).map(Restore::Push);
        run()
    }
}

// Guards never escape the synchronous callback boundary, so restoration is LIFO.
enum Restore {
    Pop,
    Push(Entry),
}

impl Drop for Restore {
    fn drop(&mut self) {
        STACK.with_borrow_mut(|stack| match self {
            Self::Pop => {
                stack.pop();
            }
            Self::Push(frame) => stack.push(*frame),
        });
    }
}
