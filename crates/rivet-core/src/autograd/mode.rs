//! Grad mode belongs to the calling thread. A worker doing Tensor operations
//! can capture the caller's bool and install it with a fresh guard.
use std::{
    cell::{Cell, RefCell},
    marker::PhantomData,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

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

/// Process-wide identity of a dynamic transform invocation. Zero is
/// reserved for eager execution and cannot be issued to a traced frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TraceId(u64);

impl TraceId {
    pub(super) const EAGER: Self = Self(0);

    fn fresh() -> crate::Result<Self> {
        use std::sync::atomic::AtomicU64;
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map(Self)
            .map_err(|_| crate::Error::InvalidArgument {
                op: "trace",
                reason: "trace identity exhausted",
            })
    }

    pub(super) fn is_eager(self) -> bool {
        self == Self::EAGER
    }

    pub(super) fn as_u64(self) -> u64 {
        self.0
    }
}

// The empty handle represents eager execution and needs no allocation.

#[derive(Clone, Default)]
pub(crate) struct Layer(Option<Arc<Frame>>);

pub(crate) struct Frame {
    closed: AtomicBool,
    opaque_use: AtomicBool,
    pub(crate) id: TraceId,
    pub(crate) parent: TraceId,
    pub(crate) outer: Layer,
    pub(crate) depth: usize,
    forward: bool,
    tracing_tangents: bool,
}

impl std::ops::Deref for Layer {
    type Target = Frame;
    fn deref(&self) -> &Frame {
        static EAGER: Frame = Frame {
            closed: AtomicBool::new(false),
            opaque_use: AtomicBool::new(false),
            id: TraceId::EAGER,
            parent: TraceId::EAGER,
            outer: Layer(None),
            depth: 0,
            forward: false,
            tracing_tangents: false,
        };
        self.0.as_deref().unwrap_or(&EAGER)
    }
}

impl Layer {
    // A detached operand or a value-dependent predicate cannot certify a
    // function as linear, even if the surviving arithmetic looks linear.
    pub(crate) fn mark_opaque(&self) {
        if self.forward && !self.closed() {
            self.opaque_use.store(true, Ordering::Release);
        }
    }
    pub(super) fn has_opaque_use(&self) -> bool {
        self.opaque_use.load(Ordering::Acquire)
    }

    pub(super) fn forward(mut self) -> Self {
        let frame =
            Arc::get_mut(self.0.as_mut().expect("fresh transform")).expect("unshared frame");
        frame.forward = true;
        self
    }
    pub(crate) fn tracing_tangents(&self) -> bool {
        self.forward || self.tracing_tangents
    }

    pub(crate) fn closed(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|frame| frame.closed.load(Ordering::Acquire))
    }

    pub(super) fn contains_id(&self, id: TraceId) -> bool {
        let mut cursor = self;
        while cursor.id != id && !cursor.id.is_eager() {
            cursor = &cursor.outer;
        }
        cursor.id == id
    }

    // Depth orders related frames, but cannot identify siblings.
    pub(crate) fn contains(&self, other: &Layer) -> bool {
        if other.id.is_eager() {
            return true;
        }
        let mut cursor = self;
        while cursor.depth > other.depth {
            cursor = &cursor.outer;
        }
        cursor.id == other.id
    }
}

thread_local! {
    static ACTIVE: RefCell<Layer> = const { RefCell::new(Layer(None)) };
    static REVERSING: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn active() -> Layer {
    ACTIVE.with_borrow(Clone::clone)
}

pub(super) fn next(dtype: crate::DType) -> crate::Result<Layer> {
    if REVERSING.get() {
        return Err(super::higher_order("grad", dtype));
    }
    let outer = active();
    Ok(Layer(Some(Arc::new(Frame {
        closed: AtomicBool::new(false),
        opaque_use: AtomicBool::new(false),
        id: TraceId::fresh()?,
        parent: outer.id,
        depth: outer.depth + 1,
        forward: false,
        tracing_tangents: outer.tracing_tangents(),
        outer,
    }))))
}

// Only the owner closes a trace. Installing its context on a worker
// or restoring a parent after nested execution must not invalidate it.
pub(super) fn trace(layer: &Layer) -> impl Drop + use<> {
    let scope = enter(layer.clone());
    let layer = layer.clone();
    std::mem::DropGuard::new(scope, move |_| {
        layer.closed.store(true, Ordering::Release);
    })
}

pub(super) fn enter(layer: Layer) -> impl Drop {
    let previous = ACTIVE.replace(layer);
    std::mem::DropGuard::new(PhantomData::<Rc<()>>, move |_| {
        ACTIVE.replace(previous);
    })
}

pub(super) fn reverse(
    op: &'static str,
    dtype: crate::DType,
    parent: TraceId,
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
