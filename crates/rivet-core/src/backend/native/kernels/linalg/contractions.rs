//! Feature reductions read each strided row in logical order and apply the
//! affine parameters immediately before the single output cast.
use crate::backend::native::CpuElement;
use crate::backend::native::adapter::{native_output, parts};
use crate::backend::native::kernels::float::FloatElement;
use crate::{CpuStorage, DType, LayoutRef, Result};
use crate::{PrimitiveOp, primitives};

use crate::OpParams;

cpu_kernels! { KERNELS;
    FLOATS => [
        Tensordot: Structured(|[x, y], OpParams::Tensordot { left, right }, _shape|
            primitives::Tensordot.eager([x, y], (left, right))),
        LayerNorm: Structured(|xs, OpParams::FeatureNorm { normalized_shape, eps }, _shape|
            primitives::LayerNorm.eager((xs[0], xs.get(1).copied(), xs.get(2).copied()), (normalized_shape, *eps))),
        RmsNorm: Structured(|xs, OpParams::FeatureNorm { normalized_shape, eps }, _shape|
            primitives::RmsNorm.eager((xs[0], xs.get(1).copied()), (normalized_shape, *eps))),
        Einsum: Composite,
        TensordotAxes: Composite,
    ],
}

type Input<'a> = (&'a CpuStorage, LayoutRef<'a>);

fn feature_norm(
    x: Input<'_>,
    width: usize,
    weight: Option<Input<'_>>,
    bias: Option<Input<'_>>,
    eps: f64,
    center: bool,
) -> Result<CpuStorage> {
    match x.0.dtype() {
        DType::F16 => normalize::<half::f16>(x, width, weight, bias, eps, center),
        DType::BF16 => normalize::<half::bf16>(x, width, weight, bias, eps, center),
        DType::F32 => normalize::<f32>(x, width, weight, bias, eps, center),
        DType::F64 => normalize::<f64>(x, width, weight, bias, eps, center),
        _ => unreachable!("tensor checked floating dtype"),
    }
}

fn elements<T: CpuElement + FloatElement>(
    (storage, x): Input<'_>,
) -> Result<impl Iterator<Item = f64> + '_> {
    let data = T::cpu_storage_as_slice(storage)?;
    Ok(x.strided_index().map(|i| data[i].to_f64()))
}

fn normalize<T: CpuElement + FloatElement>(
    x: Input<'_>,
    width: usize,
    weight: Option<Input<'_>>,
    bias: Option<Input<'_>>,
    eps: f64,
    center: bool,
) -> Result<CpuStorage> {
    let mut scales = elements::<T>(x)?;
    let mut moments = elements::<T>(x)?;
    let mut values = elements::<T>(x)?;
    let mut weights = weight.map(elements::<T>).transpose()?;
    let mut biases = bias.map(elements::<T>).transpose()?;
    let sqrt_eps = eps.sqrt();
    T::into_cpu_storage_writer(x.1.checked_elem_count()?, |out| {
        for _ in 0..x.1.elem_count() / width {
            // Scaling by a power of two preserves low bits and prevents
            // overflow in the squared terms for very large finite inputs.
            let max = scales
                .by_ref()
                .take(width)
                .fold(0.0f64, |m, v| m.max(v.abs()));
            let scale = f64::from_bits(max.to_bits() & 0x7ff0_0000_0000_0000).max(sqrt_eps);
            let mut origin = 0.;
            let mut mean = 0.;
            let mut squares = 0.;
            for (i, x) in moments.by_ref().take(width).enumerate() {
                let scaled = x / scale;
                if center {
                    if i == 0 {
                        origin = scaled;
                    }
                    let shifted = scaled - origin;
                    let delta = shifted - mean;
                    mean += delta / (i + 1) as f64;
                    squares += delta * (shifted - mean);
                } else {
                    squares += scaled * scaled;
                }
            }
            let denominator = (squares / width as f64).sqrt().hypot(sqrt_eps / scale);
            for x in values.by_ref().take(width) {
                // A constant group can have both zero variance and a scaled
                // epsilon below the smallest representable F64.
                let y = if denominator == 0. {
                    0.
                } else {
                    ((x / scale - origin) - mean) / denominator
                };
                let w = weights.as_mut().and_then(Iterator::next).unwrap_or(1.);
                let b = biases.as_mut().and_then(Iterator::next).unwrap_or(0.);
                out.write_next(T::from_f64(y * w + b))?;
            }
        }
        Ok(())
    })
}

cpu_kernels!(@bind internal_kernel FeatureNorm (x, width, weight, bias, eps, center) {
    let output = feature_norm(
        parts(x),
        width,
        weight.map(parts),
        bias.map(parts),
        eps,
        center,
    )?;
    native_output((output, x.shape().clone()))
});
