//! Visit tensor operands before eager execution, including optional operands,
//! index tensors and immutable inputs to exclusive updates.
use crate::{AdvancedIndex, ExclusiveTensor, Result, Tensor};
use std::borrow::Borrow;

/// Input contract for typed binding. Implementations must check every tensor
/// operand before a kernel can read data, write a destination or draw samples.
pub trait PrimitiveInputs {
    fn check_eager(&self) -> Result<()>;
}

impl PrimitiveInputs for () {
    fn check_eager(&self) -> Result<()> {
        Ok(())
    }
}

impl PrimitiveInputs for &mut ExclusiveTensor {
    fn check_eager(&self) -> Result<()> {
        Ok(())
    }
}

impl PrimitiveInputs for &Tensor {
    fn check_eager(&self) -> Result<()> {
        self.require_concrete()
    }
}

impl<const N: usize> PrimitiveInputs for [&Tensor; N] {
    #[inline]
    fn check_eager(&self) -> Result<()> {
        self.iter().try_for_each(|x| x.require_concrete())
    }
}

impl<T: Borrow<Tensor>> PrimitiveInputs for &[T] {
    fn check_eager(&self) -> Result<()> {
        self.iter().try_for_each(|x| x.borrow().require_concrete())
    }
}

impl PrimitiveInputs for Option<&Tensor> {
    fn check_eager(&self) -> Result<()> {
        if let Some(x) = self {
            x.require_concrete()?;
        }
        Ok(())
    }
}

impl PrimitiveInputs for &[AdvancedIndex<'_>] {
    fn check_eager(&self) -> Result<()> {
        for index in *self {
            if let AdvancedIndex::Tensor(x) = index {
                x.require_concrete()?;
            }
        }
        Ok(())
    }
}

impl<A: PrimitiveInputs, B: PrimitiveInputs> PrimitiveInputs for (A, B) {
    fn check_eager(&self) -> Result<()> {
        self.0.check_eager()?;
        self.1.check_eager()
    }
}

impl<A: PrimitiveInputs, B: PrimitiveInputs, C: PrimitiveInputs> PrimitiveInputs for (A, B, C) {
    fn check_eager(&self) -> Result<()> {
        self.0.check_eager()?;
        self.1.check_eager()?;
        self.2.check_eager()
    }
}
