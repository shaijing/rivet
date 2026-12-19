//! Affine U8 cache encoding. Parameters are ordinary tensors so callers can
//! store them alongside codes and choose how to name an archive's entries.

use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{DType, Result};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Quantization;
    183: ToMask => Tensor::to_mask, Kernel, Fixed(1) -> Tensor [] => predicate jvp(Zero) batch(Elementwise) ir(Plain "rivet.to_mask") lowering(Decomposition shared(all));
    201: Quantize => Tensor::quantize, Kernel, Fixed(3) -> Tensor [axis] => special jvp(Zero) ir(Quantize "rivet.quantize") lowering(Decomposition shared(float) => quantization);
    202: QuantizeDynamic => Tensor::quantize_dynamic, Kernel, Fixed(1) -> Triple [axis] => special jvp(Custom) jet(Recurrence) ir(Quantize "rivet.quantize_dynamic") lowering(Decomposition shared(float) => quantization);
    209: Dequantize => Tensor::dequantize, Kernel, Fixed(3) -> Tensor [axis, dtype] => special jvp(Custom) jet(Linear) ir(Dequantize "rivet.dequantize") lowering(Decomposition shared(mask) => quantization);
}

impl Tensor {
    /// Convert nonzero values, including NaN, to canonical U8 mask bytes.
    pub fn to_mask(&self) -> Result<Self> {
        bind(primitives::ToMask, [self], ())
    }

    /// Round the scaled input to nearest even, add the zero point and saturate
    /// to [0, 255]. An axis selects per-channel parameters.
    pub fn quantize(&self, scale: &Self, zero_point: &Self, axis: Option<isize>) -> Result<Self> {
        bind(primitives::Quantize, [self, scale, zero_point], axis)
    }

    /// Return (codes, F64 scales, U8 zero points), including zero in each
    /// calibration range. Empty and all-zero channels use scale 1 and zero 0.
    pub fn quantize_dynamic(&self, axis: Option<isize>) -> Result<(Self, Self, Self)> {
        bind(primitives::QuantizeDynamic, [self], axis)
    }

    /// Decode U8 codes to a floating dtype with the original calibration axis.
    pub fn dequantize(
        &self,
        scale: &Self,
        zero_point: &Self,
        axis: Option<isize>,
        dtype: DType,
    ) -> Result<Self> {
        bind(
            primitives::Dequantize,
            [self, scale, zero_point],
            (axis, dtype),
        )
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::ToMask {
    type Output = Tensor;
}

impl Eager<[&Tensor; 3], Option<isize>> for primitives::Quantize {
    type Output = Tensor;
}

impl Eager<[&Tensor; 1], Option<isize>> for primitives::QuantizeDynamic {
    type Output = (Tensor, Tensor, Tensor);
}

impl Eager<[&Tensor; 3], (Option<isize>, DType)> for primitives::Dequantize {
    type Output = Tensor;
}
