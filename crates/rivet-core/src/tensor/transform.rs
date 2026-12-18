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

#[derive(Clone, Copy)]
struct Entry {
    frame: TransformFrame,
    // Length of the active prefix of one Taylor expansion, or zero for
    // ordinary scopes. Adjacent, nested expansions stay independent.
    order: usize,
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
        let frame = TransformFrame {
            id: TraceId::fresh(),
            kind,
        };
        STACK.with_borrow_mut(|stack| stack.push(Entry { frame, order: 0 }));
        let _restore = Restore::Pop;
        run()
    }

    pub(super) fn series<R>(order: usize, run: impl FnOnce(&[TransformFrame]) -> R) -> R {
        let frames: Vec<_> = (0..order)
            .map(|_| TransformFrame {
                id: TraceId::fresh(),
                kind: TransformKind::Jvp,
            })
            .collect();
        let base = Self::depth();
        STACK.with_borrow_mut(|stack| {
            stack.extend(frames.iter().enumerate().map(|(i, &frame)| Entry {
                frame,
                order: i + 1,
            }))
        });
        let _restore = Restore::Truncate(base);
        run(&frames)
    }

    pub(super) fn series_order() -> usize {
        STACK.with_borrow(|stack| stack.last().map_or(0, |e| e.order))
    }

    // Evaluate coefficient recurrences outside only the current series.
    // Outer transformations can still differentiate the coefficient tensors.
    pub(super) fn outside_series<R>(run: impl FnOnce(&[TransformFrame]) -> R) -> R {
        let order = Self::series_order();
        let suffix = STACK.with_borrow_mut(|stack| stack.split_off(stack.len() - order));
        let frames: Vec<_> = suffix.iter().map(|e| e.frame).collect();
        let _restore = Restore::Extend(suffix);
        run(&frames)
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
    Truncate(usize),
    Extend(Vec<Entry>),
}

impl Drop for Restore {
    fn drop(&mut self) {
        STACK.with_borrow_mut(|stack| match self {
            Self::Pop => {
                stack.pop();
            }
            Self::Push(frame) => stack.push(*frame),
            Self::Truncate(n) => stack.truncate(*n),
            Self::Extend(entries) => stack.append(entries),
        });
    }
}
