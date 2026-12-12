//! On-demand node state. No registry owns a graph, and callbacks never
//! execute under a hook registry or gradient slot lock.
use super::{
    AutogradError, AutogradErrorKind as Kind,
    graph::{Node, NodeKind},
};
use crate::{DType, Error, Result, Shape, Tensor};
use std::{
    cell::Cell,
    marker::PhantomData,
    panic::Location,
    rc::Rc,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Clone, Copy, Debug)]
pub struct AnomalyOptions {
    pub check_nan: bool,
    pub check_inf: bool,
}
impl Default for AnomalyOptions {
    fn default() -> Self {
        Self {
            check_nan: true,
            check_inf: true,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Monitor {
    options: AnomalyOptions,
    location: Option<fn() -> Option<String>>,
}
thread_local! {static MONITOR: Cell<Option<Monitor>> = const {Cell::new(None)};}

/// Restore the previous detector on scope exit, including during unwinding.
#[must_use]
pub struct AnomalyGuard {
    previous: Option<Monitor>,
    local: PhantomData<Rc<()>>,
}
impl AnomalyGuard {
    pub fn new(options: AnomalyOptions) -> Self {
        Self::with_location(options, None)
    }
    /// A frontend can supply its own source location, in addition to Rust's.
    pub fn with_location(
        options: AnomalyOptions,
        location: Option<fn() -> Option<String>>,
    ) -> Self {
        Self {
            previous: MONITOR.replace(Some(Monitor { options, location })),
            local: PhantomData,
        }
    }
}
impl Drop for AnomalyGuard {
    fn drop(&mut self) {
        MONITOR.set(self.previous);
    }
}

pub fn detect_anomaly<R>(f: impl FnOnce() -> R) -> R {
    let _scope = AnomalyGuard::new(AnomalyOptions::default());
    f()
}

pub(crate) struct Trace {
    options: AnomalyOptions,
    output: Shape,
    dtype: DType,
    inputs: Vec<(Shape, DType)>,
    location: String,
}

#[inline]
pub(crate) fn enabled() -> bool {
    MONITOR.get().is_some()
}

#[cold]
#[track_caller]
pub(crate) fn capture<'a>(output: &Tensor, inputs: impl Iterator<Item = &'a Tensor>) -> Arc<Trace> {
    let monitor = MONITOR.get().expect("detector enabled");
    let mut location = Location::caller().to_string();
    if let Some(caller) = monitor.location.and_then(|f| f()) {
        location.push_str(" at ");
        location.push_str(&caller);
    }
    Arc::new(Trace {
        options: monitor.options,
        location,
        output: output.shape().clone(),
        dtype: output.dtype(),
        inputs: inputs.map(|x| (x.shape().clone(), x.dtype())).collect(),
    })
}

type Hook = Arc<dyn Fn(&Tensor) -> Result<Option<Tensor>> + Send + Sync>;

#[derive(Default)]
pub(crate) struct Extras {
    pub(super) backward: std::sync::atomic::AtomicUsize,
    trace: Option<Arc<Trace>>,
    hooks: Mutex<Vec<(u64, Hook)>>,
    retained: OnceLock<Mutex<Option<Tensor>>>,
}

/// Removing a hook twice is harmless. Dropping the handle leaves it active.
pub struct HookHandle {
    owner: Weak<Node>,
    id: u64,
}

impl HookHandle {
    pub fn remove(&self) -> Result<bool> {
        let Some(node) = self.owner.upgrade() else {
            return Ok(false);
        };
        let mut hooks = node
            .extras()
            .hooks
            .lock()
            .map_err(|_| Error::InvalidArgument {
                op: "remove_hook",
                reason: "hook registry is poisoned",
            })?;
        let Some(index) = hooks.iter().position(|(id, _)| *id == self.id) else {
            return Ok(false);
        };
        let entry = hooks.remove(index);
        drop(hooks);
        drop(entry);
        Ok(true)
    }
}

fn error(
    kind: Kind,
    op: &'static str,
    t: &Tensor,
    reason: impl Into<std::borrow::Cow<'static, str>>,
) -> Error {
    Error::Autograd(AutogradError {
        kind,
        op,
        dtype: t.dtype(),
        reason: reason.into(),
    })
}

impl Tensor {
    /// Observe the finalized incoming gradient or replace it before propagation.
    pub fn register_hook(
        &self,
        hook: impl Fn(&Tensor) -> Result<Option<Tensor>> + Send + Sync + 'static,
    ) -> Result<HookHandle> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let node = self.history().ok_or_else(|| {
            error(
                Kind::NoGraph,
                "register_hook",
                self,
                "requires gradient history",
            )
        })?;
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        node.extras()
            .hooks
            .lock()
            .map_err(|_| {
                error(
                    Kind::LockPoisoned,
                    "register_hook",
                    self,
                    "hook registry is poisoned",
                )
            })?
            .push((id, Arc::new(hook)));
        Ok(HookHandle {
            owner: Arc::downgrade(node),
            id,
        })
    }
    /// Retain this intermediate's gradient on explicit backward calls.
    pub fn retain_grad(&self) -> Result<()> {
        let node = self.history().ok_or_else(|| {
            error(
                Kind::NoGraph,
                "retain_grad",
                self,
                "requires gradient history",
            )
        })?;
        super::reject_temporary(self, "retain_grad")?;
        if !self.is_leaf() {
            node.extras().retained.get_or_init(|| Mutex::new(None));
        }
        Ok(())
    }
}

impl Node {
    pub(super) fn extras(&self) -> &Extras {
        self.extras.get_or_init(Default::default)
    }

    pub(crate) fn attach_trace(&self, trace: Arc<Trace>) {
        if let Some(outer) = &self.outer {
            outer.attach_trace(trace.clone());
        }
        let _ = self.extras.set(Box::new(Extras {
            trace: Some(trace),
            ..Default::default()
        }));
    }
    pub(super) fn metadata(&self) -> Option<(&Shape, DType)> {
        self.extras
            .get()?
            .trace
            .as_ref()
            .map(|t| (&t.output, t.dtype))
    }
    pub(crate) fn retained(&self) -> Option<&Mutex<Option<Tensor>>> {
        if let NodeKind::Leaf { slot } = &self.kind {
            return slot.as_ref();
        }
        self.extras.get()?.retained.get()
    }
    pub(super) fn run_hooks(&self, mut grad: Tensor, record: bool) -> Result<Tensor> {
        let Some(extra) = self.extras.get() else {
            return Ok(grad);
        };
        let hooks = extra
            .hooks
            .lock()
            .map_err(|_| {
                error(
                    Kind::LockPoisoned,
                    "backward",
                    &grad,
                    "hook registry is poisoned",
                )
            })?
            .clone();
        for (_, hook) in hooks {
            if let Some(next) = hook(&grad)? {
                if next.dtype() != grad.dtype()
                    || next.shape() != grad.shape()
                    || !next.device().same_device(grad.device())
                {
                    return Err(error(
                        Kind::SeedMismatch,
                        "register_hook",
                        &next,
                        format!(
                            "hook expected {:?} {} on {:?}, got {:?} {} on {:?}",
                            grad.dims(),
                            grad.dtype().name(),
                            grad.device(),
                            next.dims(),
                            next.dtype().name(),
                            next.device()
                        ),
                    ));
                }
                if next
                    .history()
                    .is_some_and(|n| !super::mode::active().contains(&n.layer))
                {
                    return Err(super::higher_order("register_hook", grad.dtype()));
                }
                grad = if !record && next.history().is_some_and(|n| n.layer.id.is_eager()) {
                    next.detach()
                } else {
                    next
                };
                self.check(&grad, "hook")?;
            }
        }
        Ok(grad)
    }

    #[inline]
    pub(super) fn check(&self, value: &Tensor, phase: &str) -> Result<()> {
        if self.extras.get().is_none() && !enabled() {
            return Ok(());
        }
        self.check_monitored(value, phase)
    }

    #[cold]
    fn check_monitored(&self, value: &Tensor, phase: &str) -> Result<()> {
        let trace = self.extras.get().and_then(|e| e.trace.as_ref());
        let Some(options) = MONITOR
            .get()
            .map(|m| m.options)
            .or_else(|| trace.map(|t| t.options))
        else {
            return Ok(());
        };
        let kind = if options.check_nan && value.contains_nan()? {
            "NaN"
        } else if options.check_inf && value.is_inf()?.any()?.to_bool()? {
            "Inf"
        } else {
            return Ok(());
        };
        let site = trace.map_or_else(
            || "forward site unavailable (enable detection during forward)".to_string(),
            |s| {
                format!(
                    "input shapes/dtypes {:?}, output {:?} {}, forward {}",
                    s.inputs,
                    s.output.dims(),
                    s.dtype.name(),
                    s.location
                )
            },
        );
        Err(error(
            Kind::Anomaly,
            self.op_name(),
            value,
            format!(
                "{kind} in {phase} at {:?}, gradient shape {:?}, {site}",
                self.id,
                value.dims()
            ),
        ))
    }
}

pub(super) fn options() -> Option<AnomalyOptions> {
    MONITOR.get().map(|m| m.options)
}
