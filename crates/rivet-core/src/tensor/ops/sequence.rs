use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Result, TensorElement};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Sequence;
    115: PadSequence => Tensor::pad_sequence, Kernel, Variadic(1) -> Pair [fill, side] => join jvp(Custom) jet(Recurrence) param(Mixed) ir(PadSequence "rivet.pad_sequence") lowering(Decomposition shared(all) => padded_join);
    116: MaskedSum => Tensor::masked_sum, Kernel, Fixed(2) -> Tensor [dims, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(MaskedReduction "rivet.masked_sum") lowering(Decomposition, cpu_all);
    117: MaskedMean => Tensor::masked_mean, Kernel, Fixed(2) -> Tensor [dims, keepdim] => reduce jvp(Custom) jet(Linear) batch(Reduction) ir(MaskedReduction "rivet.masked_mean") lowering(Decomposition shared(all));
    128: LengthsToMask => Tensor::lengths_to_mask, Kernel, Fixed(1) -> Tensor [max_len, side] => special jvp(Zero) ir(LengthsToMask "rivet.lengths_to_mask") lowering(Decomposition shared(integer) => mask_counts);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PaddingSide {
    Left,
    #[default]
    Right,
}

impl Tensor {
    /// Stack [length, ...] samples as [batch, longest, ...] and return their
    /// original I64 lengths. All trailing dimensions must match.
    pub fn pad_sequence<T: TensorElement>(
        tensors: &[&Self],
        fill: T,
        side: PaddingSide,
    ) -> Result<(Self, Self)> {
        bind(primitives::PadSequence, tensors, (fill, side))
    }

    /// A U8 validity mask, independent of the actual padding value.
    pub fn lengths_to_mask(&self, max_len: Option<usize>, side: PaddingSide) -> Result<Self> {
        bind(primitives::LengthsToMask, [self], (max_len, side))
    }

    /// Sum selected values after broadcasting. None reduces every axis.
    pub fn masked_sum(&self, mask: &Self, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        bind(primitives::MaskedSum, [self, mask], (dims, keepdim))
    }

    /// Mean of selected values. Fully masked groups yield zero. Integers
    /// accumulate in I128 and divide once, truncating toward zero.
    pub fn masked_mean(&self, mask: &Self, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        bind(primitives::MaskedMean, [self, mask], (dims, keepdim))
    }
}

impl<T: TensorElement> Eager<&[&Tensor], (T, PaddingSide)> for primitives::PadSequence {
    type Output = (Tensor, Tensor);
}

impl Eager<[&Tensor; 1], (Option<usize>, PaddingSide)> for primitives::LengthsToMask {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], (Option<&[isize]>, bool)> for primitives::MaskedSum {
    type Output = Tensor;
}

impl Eager<[&Tensor; 2], (Option<&[isize]>, bool)> for primitives::MaskedMean {
    type Output = Tensor;
}
