//! Guard tensor-valued input positions before entering uninstrumented kernels.
use super::Tensor;

impl Tensor {
    /// Keep identity for ordinary fast paths, but never let a no-grad
    /// operation return a handle with the original history.
    #[inline]
    pub(super) fn untracked_alias(&self) -> Self {
        #[cfg(feature = "autograd")]
        if self.requires_grad() && !crate::autograd::is_grad_enabled() {
            return self.detach();
        }
        self.clone()
    }

    /// Reject graph-bearing values at explicit data export boundaries,
    /// including while recording is disabled.
    #[cfg(feature = "autograd")]
    pub fn check_detached(&self, op: &'static str) -> crate::Result<()> {
        if self.requires_grad() {
            return Err(unsupported(
                self,
                op,
                "detach the tensor before exporting its values",
            ));
        }
        Ok(())
    }

    /// Reports executable reverse rules. Recording a forward node alone
    /// does not imply that its derivative can already be evaluated.
    #[cfg(feature = "autograd")]
    pub fn supports_backward(&self, op: crate::BackendOp, dtype: crate::DType) -> bool {
        self.device().supports_backward(op, dtype)
    }

    /// Query a reverse derivative order on this tensor's device.
    #[cfg(feature = "autograd")]
    pub fn supports_backward_order(
        &self,
        op: crate::BackendOp,
        dtype: crate::DType,
        order: usize,
    ) -> bool {
        self.device().supports_backward_order(op, dtype, order)
    }
}

#[cfg(feature = "autograd")]
#[cold]
fn unsupported(t: &Tensor, op: &'static str, reason: &'static str) -> crate::Error {
    use crate::autograd::{AutogradError, AutogradErrorKind};
    crate::Error::Autograd(AutogradError {
        kind: AutogradErrorKind::BackwardUnsupported,
        op,
        dtype: t.dtype(),
        reason: reason.into(),
    })
}

#[cfg(feature = "autograd")]
pub(super) mod inputs {
    use super::{Tensor, unsupported};
    use crate::{AdvancedIndex, Result};

    pub(crate) trait CheckInput {
        fn check_input(&self, op: &'static str) -> Result<()>;
    }

    impl CheckInput for Tensor {
        #[inline]
        fn check_input(&self, op: &'static str) -> Result<()> {
            if self.requires_grad() {
                return check_tracked(self, op);
            }
            Ok(())
        }
    }

    // Keep TLS lookup and error construction off the untracked view path.
    #[cold]
    #[inline(never)]
    fn check_tracked(tensor: &Tensor, op: &'static str) -> Result<()> {
        if crate::autograd::is_grad_enabled() {
            return Err(unsupported(
                tensor,
                op,
                "no gradient rule for this operation",
            ));
        }
        Ok(())
    }

    impl<T: CheckInput + ?Sized> CheckInput for &T {
        #[inline]
        fn check_input(&self, op: &'static str) -> Result<()> {
            T::check_input(self, op)
        }
    }

    impl<T: CheckInput> CheckInput for [T] {
        fn check_input(&self, op: &'static str) -> Result<()> {
            self.iter().try_for_each(|t| t.check_input(op))
        }
    }

    impl<T: CheckInput> CheckInput for Option<T> {
        fn check_input(&self, op: &'static str) -> Result<()> {
            match self {
                Some(t) => t.check_input(op),
                None => Ok(()),
            }
        }
    }

    impl CheckInput for AdvancedIndex<'_> {
        fn check_input(&self, op: &'static str) -> Result<()> {
            match self {
                AdvancedIndex::Basic(_) => Ok(()),
                AdvancedIndex::Tensor(t) => t.check_input(op),
            }
        }
    }
}
