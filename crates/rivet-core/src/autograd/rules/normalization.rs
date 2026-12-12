//! Layer and RMS normalization over a trailing block of nonempty axes.
use crate::autograd::{graph::SavedTensor, sum_to_shape};
use crate::cpu_backend::{contractions::row_stats, math::FloatElement};
use crate::{DType, Error, Result, Shape, Storage, Tensor, WithDType};
use std::sync::Arc;

// Isolate the optional feature parameter metadata from unrelated graph nodes.
#[derive(Clone, Debug)]
pub(crate) enum NormRule {
    Forward(Box<Features>),
    Cast(DType),
    Inverse {
        normalized: Arc<SavedTensor>,
        inverse: Arc<SavedTensor>,
        rows: Option<Arc<SavedTensor>>,
        center: bool,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct Features {
    x: Option<Arc<SavedTensor>>,
    weight: Option<Arc<SavedTensor>>,
    weight_shape: Option<Shape>,
    bias_shape: Option<Shape>,
    width: usize,
    eps: f64,
    center: bool,
}

impl NormRule {
    pub(in crate::autograd) fn push(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
        d: &Tensor,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Tensor> {
        let ctx = super::Context(node, d.requires_grad());
        match self {
            Self::Cast(_) => cast(d, dtype),
            Self::Inverse { .. } => {
                let ones = Tensor::ones(shape, dtype, d.device())?;
                self.apply(0, &ones, &ctx)?.mul(d)?.sum_keepdim(1)
            }
            Self::Forward(f) => match position {
                // The unweighted Jacobian is symmetric. Weight scaling
                // follows the direction contraction in forward mode.
                0 => {
                    if let Some(w) = &f.weight {
                        let mut unweighted = (**f).clone();
                        unweighted.weight = None;
                        unweighted
                            .gradient(d, true, &ctx)?
                            .broadcast_mul(&ctx.input(w, 1)?)
                    } else {
                        f.gradient(d, true, &ctx)
                    }
                }
                1 => f.gradient(&d.broadcast_as(shape)?, false, &ctx),
                _ => d.broadcast_as(shape),
            },
        }
    }

    pub(crate) fn save(
        x: &Tensor,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        width: usize,
        eps: f64,
        center: bool,
    ) -> Result<Self> {
        let op = if center { "layer_norm" } else { "rms_norm" };
        let tracked_shape = |t: &Tensor| t.requires_grad().then(|| t.shape().clone());
        let weight_shape = weight.and_then(tracked_shape);
        let bias_shape = bias.and_then(tracked_shape);
        // db depends only on the seed. dw requires the unweighted normalized
        // samples. Save the scale itself only to propagate into the input.
        let saved_x = (x.requires_grad() || weight_shape.is_some())
            .then(|| x.save_value(op))
            .transpose()?;
        let saved_weight = weight
            .filter(|_| x.requires_grad())
            .map(|w| w.save_value(op))
            .transpose()?;
        Ok(Self::Forward(Box::new(Features {
            x: saved_x,
            weight: saved_weight,
            weight_shape,
            bias_shape,
            width,
            eps,
            center,
        })))
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &super::Context<'_>,
    ) -> Result<Tensor> {
        let features = match self {
            Self::Forward(features) => features,
            Self::Cast(dtype) => return cast(grad, *dtype),
            Self::Inverse {
                normalized,
                inverse,
                rows,
                center,
            } => {
                if ctx.recording()
                    && let Some(rows) = rows
                {
                    let x = ctx.input(rows, 0)?;
                    let r = ctx.output(inverse)?;
                    let width = x.dims()[1];
                    let centered = if *center {
                        let shifted = x.broadcast_sub(&x.narrow(1, 0, 1)?)?;
                        shifted.broadcast_sub(&shifted.mean_keepdim(1)?)?
                    } else {
                        x
                    };
                    // dr/dx = -centered(x) r^3 / width. Keep both
                    // dependencies live for all subsequent transforms.
                    let z = centered.broadcast_mul(&r)?;
                    return z
                        .broadcast_mul(grad)?
                        .broadcast_mul(&r)?
                        .broadcast_mul(&r)?
                        .affine(-1. / width as f64, 0.);
                }
                // r = (mean(c²)+eps)^(-1/2), z = c*r. Centering
                // contributes no extra term because centered z sums to zero.
                return inverse_grad(normalized, inverse, grad);
            }
        };
        let missing = Error::InvalidArgument {
            op: "normalization_backward",
            reason: "missing parameter metadata",
        };
        match position {
            0 => features.gradient(grad, true, ctx),
            1 => sum_to_shape(
                &features.gradient(grad, false, ctx)?,
                features.weight_shape.as_ref().ok_or(missing)?,
            ),
            2 => sum_to_shape(grad, features.bias_shape.as_ref().ok_or(missing)?),
            _ => Err(missing),
        }
    }
}

// Keep the normalized value in the product before rounding r². In
// particular, zero-centered data has zero curvature even if r² overflows.
fn inverse_grad(z: &SavedTensor, r: &SavedTensor, grad: &Tensor) -> Result<Tensor> {
    let Storage::Cpu(samples) = z.storage.as_ref();
    let Storage::Cpu(inverses) = r.storage.as_ref();
    let samples = f64::cpu_storage_as_slice(samples)?;
    let inverses = f64::cpu_storage_as_slice(inverses)?;
    let width = z.layout.dims()[1];
    grad.with_cpu_storage_inner(|storage, layout| {
        let seeds = f64::cpu_storage_ref_as_slice(storage)?;
        let mut indices = z.layout.strided_index();
        Tensor::from_exact_writer(z.layout.shape(), grad.device(), |out| {
            for (i, j) in layout.strided_index().zip(r.layout.strided_index()) {
                let g = seeds[i];
                let inv = inverses[j];
                for k in indices.by_ref().take(width) {
                    let v = super::arithmetic::product([-g, samples[k], inv, inv], [width as f64]);
                    out.write_next(v)?;
                }
            }
            Ok(())
        })
    })
}

// The fused kernel accumulates in F64. Match it for nested calls, where
// even the inverse standard deviation need not fit the input dtype.
pub(in crate::autograd) fn cast(value: &Tensor, dtype: DType) -> Result<Tensor> {
    if value.dtype() == dtype {
        return Ok(value.clone());
    }
    value.detach().to_dtype(dtype)?.record([value], || {
        Ok(crate::autograd::VjpRule::Norm(NormRule::Cast(
            value.dtype(),
        )))
    })
}

impl Features {
    fn gradient(&self, grad: &Tensor, input: bool, ctx: &super::Context<'_>) -> Result<Tensor> {
        let x = self.x.as_deref().ok_or(Error::InvalidArgument {
            op: "normalization_backward",
            reason: "missing saved input",
        })?;
        if ctx.recording() && grad.elem_count() != 0 {
            let value = ctx.input(x, 0)?;
            let weight = self
                .weight
                .as_deref()
                .map(|w| ctx.input(w, 1))
                .transpose()?;
            if value.requires_grad()
                || grad.requires_grad()
                || weight.as_ref().is_some_and(Tensor::requires_grad)
            {
                let shape = (grad.elem_count() / self.width, self.width);
                let rows = cast(&value, DType::F64)?.reshape(shape)?;
                let seed = cast(grad, DType::F64)?;
                let z = if self.center {
                    rows.layer_norm(&[self.width], None, None, self.eps)?
                } else {
                    rows.rms_norm(&[self.width], None, self.eps)?
                };
                if !input {
                    return cast(&seed.mul(&z.reshape(grad.shape())?)?, grad.dtype());
                }
                let inv = match grad.dtype() {
                    DType::F32 => self.inverse::<f32>(x, &rows)?,
                    DType::F64 => self.inverse::<f64>(x, &rows)?,
                    dtype => {
                        return Err(Error::UnsupportedDTypeForOp {
                            op: "normalization_backward",
                            dtype,
                        });
                    }
                }
                .record_with_output([&rows], |r| {
                    Ok(crate::autograd::VjpRule::Norm(NormRule::Inverse {
                        normalized: z.save_value("normalization_backward")?,
                        inverse: r.save_value("normalization_backward")?,
                        rows: rows
                            .history()
                            .filter(|n| !n.layer.parent.is_eager())
                            .map(|_| rows.save_value("normalization_backward"))
                            .transpose()?,
                        center: self.center,
                    }))
                })?;
                let g = match weight {
                    Some(w) => seed.broadcast_mul(&cast(&w, DType::F64)?)?,
                    None => seed,
                }
                .reshape(shape)?;
                // Subtract a common origin before reducing, so a constant
                // finite seed cancels even when its sum would overflow.
                let centered = if self.center {
                    let shifted = g.broadcast_sub(&g.narrow(1, 0, 1)?)?;
                    shifted.broadcast_sub(&shifted.mean_keepdim(1)?)?
                } else {
                    g
                };
                let dot = centered.mul(&z)?.mean_keepdim(1)?;
                let dx = centered
                    .sub(&z.broadcast_mul(&dot)?)?
                    .broadcast_mul(&inv)?
                    .reshape(grad.shape())?;
                return cast(&dx, grad.dtype());
            }
        }
        match grad.dtype() {
            DType::F32 => self.rows::<f32>(x, grad, input),
            DType::F64 => self.rows::<f64>(x, grad, input),
            dtype => Err(Error::UnsupportedDTypeForOp {
                op: "normalization_backward",
                dtype,
            }),
        }
    }

    // Reuse scaled forward statistics, including the constant-row branch.
    fn inverse<T: WithDType + FloatElement>(
        &self,
        x: &SavedTensor,
        rows: &Tensor,
    ) -> Result<Tensor> {
        let Storage::Cpu(data) = x.storage.as_ref();
        let data = T::cpu_storage_as_slice(data)?;
        let samples = || x.layout.strided_index().map(|i| data[i].to_f64());
        let mut scales = samples();
        let mut moments = samples();
        let count = rows.dims()[0];
        Tensor::from_exact_iter(
            (0..count).map(|_| {
                let stats = row_stats(
                    &mut scales,
                    &mut moments,
                    self.width,
                    self.eps.sqrt(),
                    self.center,
                );
                stats.inverse()
            }),
            (count, 1),
            rows.device(),
        )
    }

    fn rows<T: WithDType + FloatElement>(
        &self,
        x: &SavedTensor,
        grad: &Tensor,
        input: bool,
    ) -> Result<Tensor> {
        let Storage::Cpu(data) = x.storage.as_ref();
        let data = T::cpu_storage_as_slice(data)?;
        let samples = || x.layout.strided_index().map(|i| data[i].to_f64());
        let mut scales = samples();
        let mut moments = samples();
        let mut values = samples();
        let width = self.width;
        grad.with_cpu_storage_inner(|storage, layout| {
            let seed = T::cpu_storage_ref_as_slice(storage)?;
            let seeds = || layout.strided_index().map(|i| seed[i].to_f64());
            if !input {
                let mut g = seeds();
                return Tensor::from_exact_writer(grad.shape(), grad.device(), |out| {
                    for _ in 0..grad.elem_count() / width {
                        let stats = row_stats(
                            &mut scales,
                            &mut moments,
                            width,
                            self.eps.sqrt(),
                            self.center,
                        );
                        for (x, dy) in values.by_ref().zip(&mut g).take(width) {
                            out.write_next(T::from_f64(stats.normalized(x) * dy))?;
                        }
                    }
                    Ok(())
                });
            }
            let weight = self
                .weight
                .as_deref()
                .map(|w| -> Result<_> {
                    let Storage::Cpu(data) = w.storage.as_ref();
                    Ok((
                        T::cpu_storage_as_slice(data)?,
                        w.layout.broadcast_as(grad.shape().clone())?,
                    ))
                })
                .transpose()?;
            let weighted = || {
                let mut weights = weight
                    .as_ref()
                    .map(|(w, l)| l.strided_index().map(|i| w[i].to_f64()));
                seeds().map(move |dy| dy * weights.as_mut().and_then(Iterator::next).unwrap_or(1.))
            };
            let mut reduction = weighted();
            let mut magnitudes = weighted();
            let mut g = weighted();
            let mut projected = samples();
            Tensor::from_exact_writer(grad.shape(), grad.device(), |out| {
                for _ in 0..grad.elem_count() / width {
                    let stats = row_stats(
                        &mut scales,
                        &mut moments,
                        width,
                        self.eps.sqrt(),
                        self.center,
                    );
                    // Reserve exponent headroom for opposite extrema, the
                    // sum, and the normalized projection (|z| <= sqrt(width)).
                    let mut origin = 0.;
                    let mut scale = 1.;
                    if T::DTYPE == DType::F64 {
                        let headroom = 8. * (width.next_power_of_two() as f64).powi(2);
                        let mut row = magnitudes.by_ref().take(width);
                        let first = row.next().expect("nonempty row");
                        let largest = row.fold(first.abs(), |m, v| m.max(v.abs()));
                        if largest > f64::MAX / headroom {
                            scale = headroom;
                            if self.center {
                                origin = first / scale;
                            }
                        }
                    }
                    let down = scale.recip();
                    let mut mean = 0.;
                    let mut dot = 0.;
                    for (x, dy) in projected.by_ref().zip(&mut reduction).take(width) {
                        let dy = dy * down - origin;
                        if self.center {
                            mean += dy;
                        }
                        dot += stats.normalized(x) * dy;
                    }
                    mean /= width as f64;
                    dot /= width as f64;
                    for (x, dy) in values.by_ref().zip(&mut g).take(width) {
                        let centered = dy * down - origin - mean - stats.normalized(x) * dot;
                        let dx = if scale == 1. {
                            centered * stats.inverse()
                        } else {
                            super::arithmetic::product([centered, stats.inverse(), scale], [])
                        };
                        out.write_next(T::from_f64(dx))?;
                    }
                }
                Ok(())
            })
        })
    }
}

impl Features {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        let name = if self.center {
            "layer_norm"
        } else {
            "rms_norm"
        };
        (
            name,
            saved_bytes([self.x.as_deref(), self.weight.as_deref()]),
        )
    }
}
