//! Grad mode belongs to the calling thread. A worker doing Tensor operations
//! can capture the caller's bool and install it with a fresh guard.
use std::{cell::Cell, marker::PhantomData, rc::Rc};

thread_local! {
    static RECORDING: Cell<bool> = const { Cell::new(true) };
}

/// Whether operations on tracked inputs record history on this thread.
#[inline]
pub fn is_grad_enabled() -> bool {
    RECORDING.get()
}

/// Temporarily set the current thread's recording mode. Drop nested guards
/// in reverse order. This guard cannot be transferred to another thread.
///
/// ```compile_fail
/// use rivet_core::autograd::GradModeGuard;
/// let guard = GradModeGuard::new(false);
/// std::thread::spawn(move || drop(guard));
/// ```
#[must_use = "dropping the guard immediately restores the previous mode"]
pub struct GradModeGuard {
    previous: bool,
    local: PhantomData<Rc<()>>,
}

impl GradModeGuard {
    pub fn new(enabled: bool) -> Self {
        Self {
            previous: RECORDING.replace(enabled),
            local: PhantomData,
        }
    }
}

impl Drop for GradModeGuard {
    fn drop(&mut self) {
        RECORDING.set(self.previous);
    }
}

/// Run a closure without recording operations, restoring the caller's mode
/// even on early return or unwind. Explicit exports still require detach.
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    let _guard = GradModeGuard::new(false);
    f()
}

/// Temporarily enable recording, including within an outer no_grad scope.
pub fn enable_grad<R>(f: impl FnOnce() -> R) -> R {
    let _guard = GradModeGuard::new(true);
    f()
}

// A layer identifies one invocation, not the thread or its current depth.
// Zero is reserved for ordinary eager execution outside a transform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Layer {
    pub(crate) id: u64,
    pub(crate) parent: u64,
}

impl Layer {
    // Reserve the low bit for linearization. Unlike a thread-local flag,
    // the layer follows a temporary tensor into another worker.
    pub(super) fn forward(mut self) -> Self {
        self.id |= 1;
        self
    }
    pub(crate) fn tracing_tangents(self) -> bool {
        (self.id | self.parent) & 1 != 0
    }
}

thread_local! {
    static ACTIVE: Cell<Layer> = const { Cell::new(Layer {id:0, parent:0}) };
    static REVERSING: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn active() -> Layer {
    ACTIVE.get()
}

pub(super) fn next(dtype: crate::DType) -> crate::Result<Layer> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(2);
    let parent = active();
    if parent.parent != 0 || REVERSING.get() {
        return Err(super::higher_order("grad", dtype));
    }
    Ok(Layer {
        id: NEXT.fetch_add(2, Ordering::Relaxed),
        parent: parent.id,
    })
}

pub(super) fn enter(layer: Layer) -> impl Drop {
    let previous = ACTIVE.replace(layer);
    std::mem::DropGuard::new(PhantomData::<Rc<()>>, move |_| ACTIVE.set(previous))
}

pub(super) fn reverse(
    op: &'static str,
    dtype: crate::DType,
    parent: u64,
) -> crate::Result<impl Drop> {
    if active().id != parent || REVERSING.replace(true) {
        return Err(super::higher_order(op, dtype));
    }
    Ok(std::mem::DropGuard::new(PhantomData::<Rc<()>>, |_| {
        REVERSING.set(false)
    }))
}

/// Permit one local transform while implementing a reverse rule. Call only
/// around an internal VJP. The enclosing reverse guard stays in force when
/// the local transform returns, fails, or unwinds.
pub(super) fn local_reverse() -> impl Drop {
    let previous = REVERSING.replace(false);
    std::mem::DropGuard::new(PhantomData::<Rc<()>>, move |_| REVERSING.set(previous))
}
