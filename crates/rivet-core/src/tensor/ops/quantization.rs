//! Affine U8 cache encoding. Parameters are ordinary tensors so callers can
//! store them alongside codes and choose how to name an archive's entries.
use super::element::ReduceElement;
use crate::tensor::ops::Eager;
use crate::tensor::ops::internal_kernel::coordinate;
use crate::tensor::{RangeElement, Tensor};
use crate::{DType, Error, Result, Shape};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Quantization;
    183: ToMask => Tensor::to_mask, Kernel, Fixed(1) -> Tensor [] => predicate, Structured jvp(Zero) ir(Plain "rivet.to_mask") lowering(Decomposition, cpu);
    201: Quantize => Tensor::quantize, Kernel, Fixed(3) -> Tensor [axis] => special, Structured jvp(Zero) ir(Quantize "rivet.quantize") lowering(HostFfi);
    202: QuantizeDynamic => Tensor::quantize_dynamic, Kernel, Fixed(1) -> Triple [axis] => special, Output jvp(Custom) jet(Recurrence) ir(Quantize "rivet.quantize_dynamic") lowering(HostFfi);
    209: Dequantize => Tensor::dequantize, Kernel, Fixed(3) -> Tensor [axis, dtype] => special, Structured jvp(Custom) jet(Linear) ir(Dequantize "rivet.dequantize") lowering(HostFfi);
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "quantization",
        reason,
    }
}

struct Groups {
    shape: Shape,
    channels: usize,
    inner: usize,
    outer: usize,
}

impl Groups {
    fn new(x: &Tensor, axis: Option<isize>) -> Result<Self> {
        let n = x.elem_count();
        if let Some(axis) = axis {
            let axis = x.normalize_axis(axis)?;
            let channels = x.dims()[axis];
            // Empty views can have very large inactive dimensions.
            let inner = if n == 0 {
                0
            } else {
                x.dims()[axis + 1..].iter().product()
            };
            let outer = n.checked_div(channels * inner).unwrap_or(0);
            Ok(Self {
                shape: channels.into(),
                channels,
                inner,
                outer,
            })
        } else {
            Ok(Self {
                shape: ().into(),
                channels: 1,
                inner: n,
                outer: 1,
            })
        }
    }

    fn parameters(&self, x: &Tensor, scale: &Tensor, zero: &Tensor) -> Result<(Vec<f64>, Vec<u8>)> {
        if !x.device().same_device(scale.device()) || !x.device().same_device(zero.device()) {
            return Err(Error::DeviceMismatch);
        }
        if !scale.dtype().is_float() || !zero.dtype().is_int() {
            return Err(invalid("expected floating scales and integer zero points"));
        }
        if scale.shape() != &self.shape || (zero.rank() != 0 && zero.shape() != &self.shape) {
            return Err(invalid(
                "parameters must be scalars for per-tensor quantization or match the channel axis",
            ));
        }
        let scales = scale.to_dtype(DType::F64)?.to_vec::<f64>()?;
        if !scales.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(invalid("scales must be finite and positive"));
        }
        let zeros = zero.with_storage(|values, layout| {
            let mut zeros = Vec::new();
            zeros
                .try_reserve_exact(layout.elem_count())
                .map_err(|_| Error::ShapeElementCountOverflow)?;
            for offset in layout.strided_index() {
                zeros.push(
                    u8::try_from(coordinate(values, offset)?)
                        .map_err(|_| invalid("zero points must be in [0, 255]"))?,
                );
            }
            Ok(zeros)
        })?;
        Ok((scales, zeros))
    }

    // Visit runs of a single channel in logical order for any input layout.
    fn visit(&self, x: &Tensor, mut f: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
        let mut indices = x.strided_index()?;
        for _ in 0..self.outer {
            for channel in 0..self.channels {
                for i in indices.by_ref().take(self.inner) {
                    f(channel, i)?;
                }
            }
        }
        Ok(())
    }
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

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        numeric_type!(this.dtype(), |T| this
            .ne_scalar(<T as RangeElement>::zero()))
    }
}

impl Eager<[&Tensor; 3], Option<isize>> for primitives::Quantize {
    type Output = Tensor;

    fn eager(
        self,
        [this, scale, zero_point]: [&Tensor; 3],
        axis: Option<isize>,
    ) -> Result<Self::Output> {
        if !this.dtype().is_float() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "quantize",
                dtype: this.dtype(),
            });
        }
        let groups = Groups::new(this, axis)?;
        let (scales, zeros) = groups.parameters(this, scale, zero_point)?;
        let zero_step = usize::from(zeros.len() > 1);
        this.with_storage(|data, _| {
            numeric_type!(this.dtype(), |T| {
                let src = data.as_slice::<T>()?;
                Tensor::from_exact_writer(this.shape(), this.device(), |out| {
                    groups.visit(this, |c, i| {
                        let x = ReduceElement::to_f64(src[i]);
                        if !x.is_finite() {
                            return Err(invalid("input must be finite"));
                        }
                        let q = (x / scales[c]).round_ties_even() + f64::from(zeros[c * zero_step]);
                        out.write_next(q as u8)
                    })
                })
            })
        })
    }
}

impl Eager<[&Tensor; 1], Option<isize>> for primitives::QuantizeDynamic {
    type Output = (Tensor, Tensor, Tensor);

    fn eager(self, [this]: [&Tensor; 1], axis: Option<isize>) -> Result<Self::Output> {
        if !this.dtype().is_float() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "quantize_dynamic",
                dtype: this.dtype(),
            });
        }
        let groups = Groups::new(this, axis)?;
        let mut ranges = Vec::new();
        ranges
            .try_reserve_exact(groups.channels)
            .map_err(|_| Error::ShapeElementCountOverflow)?;
        ranges.resize(groups.channels, (0f64, 0f64));
        this.with_storage(|data, _| {
            numeric_type!(this.dtype(), |T| {
                let src = data.as_slice::<T>()?;
                groups.visit(this, |c, i| {
                    let x = ReduceElement::to_f64(src[i]);
                    if !x.is_finite() {
                        return Err(invalid("input must be finite"));
                    }
                    ranges[c].0 = ranges[c].0.min(x);
                    ranges[c].1 = ranges[c].1.max(x);
                    Ok(())
                })
            })
        })?;
        for (lo, hi) in &mut ranges {
            let span = *hi - *lo;
            let scale = if span == 0. {
                1.
            } else if span.is_infinite() {
                *hi / 255. - *lo / 255.
            } else {
                (span / 255.).max(f64::from_bits(1))
            };
            *lo = (-*lo / scale).round_ties_even();
            *hi = scale;
        }
        let scales =
            Tensor::from_exact_iter(ranges.iter().map(|&(_, s)| s), &groups.shape, this.device())?;
        let zeros = Tensor::from_exact_iter(
            ranges.iter().map(|&(z, _)| z as u8),
            &groups.shape,
            this.device(),
        )?;
        Ok((this.quantize(&scales, &zeros, axis)?, scales, zeros))
    }
}

impl Eager<[&Tensor; 3], (Option<isize>, DType)> for primitives::Dequantize {
    type Output = Tensor;

    fn eager(
        self,
        [this, scale, zero_point]: [&Tensor; 3],
        (axis, dtype): (Option<isize>, DType),
    ) -> Result<Self::Output> {
        if this.dtype() != DType::U8 || !dtype.is_float() {
            return Err(invalid(
                "dequantization requires uint8 codes and a floating output dtype",
            ));
        }
        let groups = Groups::new(this, axis)?;
        let (scales, zeros) = groups.parameters(this, scale, zero_point)?;
        let zero_step = usize::from(zeros.len() > 1);
        this.with_storage(|data, _| {
            let src = data.as_slice::<u8>()?;
            numeric_type!(dtype, |T| Tensor::from_exact_writer(
                this.shape(),
                this.device(),
                |out| {
                    groups.visit(this, |c, i| {
                        let v = (f64::from(src[i]) - f64::from(zeros[c * zero_step])) * scales[c];
                        out.write_next(<T as ReduceElement>::from_f64(v))
                    })
                }
            ))
        })
    }
}
