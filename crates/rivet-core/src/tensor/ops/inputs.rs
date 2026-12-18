//! Visit tensor operands before eager execution, including optional operands,
//! index tensors and immutable inputs to exclusive updates.
use crate::{AdvancedIndex, ExclusiveTensor, Result, Tensor, TransformFrame};
use std::borrow::Borrow;

/// Input contract for typed binding. Implementations must check every tensor
/// operand before a kernel can read data, write a destination or draw samples.
pub trait PrimitiveInputs {
    /// Operand placement for concrete execution. Factories with no inputs
    /// choose their destination from their typed parameters.
    #[cfg(feature = "xla")]
    fn primary_device(&self) -> Option<&crate::Device> {
        None
    }

    fn check(&self, frame: Option<TransformFrame>) -> Result<bool>;
}

impl PrimitiveInputs for () {
    fn check(&self, _frame: Option<TransformFrame>) -> Result<bool> {
        Ok(false)
    }
}

impl PrimitiveInputs for &mut ExclusiveTensor {
    #[cfg(feature = "xla")]
    fn primary_device(&self) -> Option<&crate::Device> {
        Some(self.device())
    }

    fn check(&self, _frame: Option<TransformFrame>) -> Result<bool> {
        Ok(false)
    }
}

impl PrimitiveInputs for &Tensor {
    #[cfg(feature = "xla")]
    fn primary_device(&self) -> Option<&crate::Device> {
        Some(self.device())
    }

    fn check(&self, frame: Option<TransformFrame>) -> Result<bool> {
        self.check_operand(frame)
    }
}

impl<const N: usize> PrimitiveInputs for [&Tensor; N] {
    #[cfg(feature = "xla")]
    fn primary_device(&self) -> Option<&crate::Device> {
        self.first().map(|x| x.device())
    }

    #[inline]
    fn check(&self, frame: Option<TransformFrame>) -> Result<bool> {
        self.iter()
            .try_fold(false, |seen, x| Ok(seen | x.check_operand(frame)?))
    }
}

impl<T: Borrow<Tensor>> PrimitiveInputs for &[T] {
    #[cfg(feature = "xla")]
    fn primary_device(&self) -> Option<&crate::Device> {
        self.first().map(|x| x.borrow().device())
    }

    fn check(&self, frame: Option<TransformFrame>) -> Result<bool> {
        self.iter()
            .try_fold(false, |seen, x| Ok(seen | x.borrow().check_operand(frame)?))
    }
}

impl PrimitiveInputs for Option<&Tensor> {
    #[cfg(feature = "xla")]
    fn primary_device(&self) -> Option<&crate::Device> {
        self.map(Tensor::device)
    }

    fn check(&self, frame: Option<TransformFrame>) -> Result<bool> {
        if let Some(x) = self {
            return x.check_operand(frame);
        }
        Ok(false)
    }
}

impl PrimitiveInputs for &[AdvancedIndex<'_>] {
    fn check(&self, frame: Option<TransformFrame>) -> Result<bool> {
        let mut seen = false;
        for index in *self {
            if let AdvancedIndex::Tensor(x) = index {
                seen |= x.check_operand(frame)?;
            }
        }
        Ok(seen)
    }
}

impl<A: PrimitiveInputs, B: PrimitiveInputs> PrimitiveInputs for (A, B) {
    #[cfg(feature = "xla")]
    fn primary_device(&self) -> Option<&crate::Device> {
        self.0.primary_device().or_else(|| self.1.primary_device())
    }

    fn check(&self, frame: Option<TransformFrame>) -> Result<bool> {
        Ok(self.0.check(frame)? | self.1.check(frame)?)
    }
}

impl<A: PrimitiveInputs, B: PrimitiveInputs, C: PrimitiveInputs> PrimitiveInputs for (A, B, C) {
    #[cfg(feature = "xla")]
    fn primary_device(&self) -> Option<&crate::Device> {
        self.0
            .primary_device()
            .or_else(|| self.1.primary_device())
            .or_else(|| self.2.primary_device())
    }

    fn check(&self, frame: Option<TransformFrame>) -> Result<bool> {
        Ok(self.0.check(frame)? | self.1.check(frame)? | self.2.check(frame)?)
    }
}
