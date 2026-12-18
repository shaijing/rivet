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
    Vjp,
    Vmap,
}

/// A snapshot of one invocation. Nested invocations of the same kind have distinct IDs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TransformFrame {
    pub id: TraceId,
    pub kind: TransformKind,
}

thread_local! {
    static STACK: RefCell<Vec<TransformFrame>> = const { RefCell::new(Vec::new()) };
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
        STACK.with_borrow(|stack| stack.last().copied())
    }

    pub(super) fn contains(id: TraceId) -> bool {
        STACK.with_borrow(|stack| stack.iter().rev().any(|frame| frame.id == id))
    }

    pub fn depth() -> usize {
        STACK.with_borrow(Vec::len)
    }

    /// Run with a fresh frame and restore the previous context on return or unwind.
    pub fn scope<R>(kind: TransformKind, run: impl FnOnce() -> R) -> R {
        let frame = TransformFrame {
            id: TraceId::fresh(),
            kind,
        };
        STACK.with_borrow_mut(|stack| stack.push(frame));
        let _restore = Restore::Pop;
        run()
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
    Push(TransformFrame),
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
