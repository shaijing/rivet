//! Gradient recording, leaf state and diagnostics for reverse-mode differentiation.
//! This stage records forward history only. Backward execution is pending.

pub(crate) mod graph;
mod mode;
pub use mode::{GradModeGuard, enable_grad, is_grad_enabled, no_grad};

use crate::DType;
use std::borrow::Cow;

/// Machine-readable category shared with the Python bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AutogradErrorKind {
    /// Explicit backward was called on a value without a graph.
    NoGraph,
    /// The value cannot become a differentiable leaf.
    InvalidLeaf,
    /// The seed is missing or has an incompatible shape, dtype or device.
    SeedMismatch,
    /// An operation has no backward rule for these inputs.
    BackwardUnsupported,
    /// The requested transform would differentiate a gradient.
    HigherOrderUnsupported,
    /// A previous panic poisoned a leaf's gradient lock.
    LockPoisoned,
}

impl AutogradErrorKind {
    /// Stable spelling for diagnostics and Python's `AutogradError.kind`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::NoGraph => "NoGraph",
            Self::InvalidLeaf => "InvalidLeaf",
            Self::SeedMismatch => "SeedMismatch",
            Self::BackwardUnsupported => "BackwardUnsupported",
            Self::HigherOrderUnsupported => "HigherOrderUnsupported",
            Self::LockPoisoned => "LockPoisoned",
        }
    }
}

/// A differentiation failure, exposed through [`crate::Error::Autograd`].
/// Callers should branch on `kind` instead of parsing the diagnostic.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{} in {op} ({}): {reason}", .kind.name(), .dtype.name())]
pub struct AutogradError {
    pub kind: AutogradErrorKind,
    /// Operation or API entry point reporting the failure.
    pub op: &'static str,
    /// Dtype of the affected value, or of the output for seed errors.
    pub dtype: DType,
    /// Context such as the expected and actual seed shapes.
    pub reason: Cow<'static, str>,
}
