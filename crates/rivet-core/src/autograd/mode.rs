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

thread_local! {
    static DIFFERENTIATING: Cell<bool> = const { Cell::new(false) };
}

// Independent of RECORDING: no_grad inside a callback must not allow nested
// differentiation. Keep the anonymous guard local to this thread.
pub(super) fn enter_derivative(op: &'static str, dtype: crate::DType) -> crate::Result<impl Drop> {
    if DIFFERENTIATING.replace(true) {
        return Err(super::higher_order(op, dtype));
    }
    Ok(std::mem::DropGuard::new(PhantomData::<Rc<()>>, |_| {
        DIFFERENTIATING.set(false)
    }))
}
