//! Reverse rules for masked selection, pointwise functions and softmax.
use crate::autograd::{VjpRule, graph::SavedTensor};
mod softmax;
use crate::{CpuStorageRef, DType, Error, Result, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum ActivationRule {
    Where(Arc<SavedTensor>),
    Exp(Arc<SavedTensor>),
    Log(Arc<SavedTensor>),
    Relu(Arc<SavedTensor>),
    LogSumExp {
        input: Arc<SavedTensor>,
        dim: usize,
    },
    LogSoftmax {
        output: Arc<SavedTensor>,
        dim: usize,
    },
    MaskedSoftmax {
        output: Arc<SavedTensor>,
        mask: Arc<SavedTensor>,
        dim: usize,
    },
    Softmax {
        output: Arc<SavedTensor>,
        dim: usize,
    },
    ScaledSoftmax {
        input: Arc<SavedTensor>,
        dim: usize,
        seed: Option<Arc<SavedTensor>>,
    },
}

// Real selection matters for non-finite seeds. Multiplying by a zero mask
// would turn a discarded NaN or infinity into NaN in the other branch.
fn select(mask: &Tensor, grad: &Tensor, keep_true: bool) -> Result<Tensor> {
    let zero = Tensor::zeros((), grad.dtype(), grad.device())?;
    if keep_true {
        mask.where_cond(grad, &zero)
    } else {
        mask.where_cond(&zero, grad)
    }
}

impl ActivationRule {
    pub(crate) fn softmax(x: &Tensor, output: &Tensor, dim: usize) -> Result<VjpRule> {
        // Retain one snapshot. Use the normal output directly except where
        // small probabilities or subtraction from one could lose digits.
        let regular = output.device().is_cuda()
            || output.with_cpu_storage_inner(|data, _| {
                Ok(match data {
                    CpuStorageRef::F32(p) => p
                        .iter()
                        .fold(true, |ok, &v| ok & (f32::MIN_POSITIVE..0.99).contains(&v)),
                    CpuStorageRef::F64(p) => p
                        .iter()
                        .fold(true, |ok, &v| ok & (f64::MIN_POSITIVE..0.99).contains(&v)),
                    _ => false,
                })
            })?;
        let rule = if regular {
            Self::Softmax {
                output: output.save_value("softmax")?,
                dim,
            }
        } else {
            Self::ScaledSoftmax {
                input: x.save_value("softmax")?,
                dim,
                seed: None,
            }
        };
        Ok(VjpRule::Activation(rule))
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &super::Context<'_>,
    ) -> Result<Tensor> {
        if grad.elem_count() == 0 {
            // Only log-sum-exp removes an axis. Empty lanes still need the
            // original input rank when accumulating with another branch.
            return match self {
                Self::LogSumExp { input, .. } => grad.reshape(input.layout.shape()),
                _ => Ok(grad.clone()),
            };
        }
        match self {
            // The two branch inputs already have broadcast nodes which
            // restore their original shapes after this selection.
            Self::Where(mask) => select(&Tensor::from_saved(mask)?, grad, position == 0),
            Self::Exp(output) => grad.mul(&ctx.output(output)?),
            Self::Log(input) => grad.div(&ctx.input(input, 0)?),
            Self::Relu(output) => {
                let y = ctx.output(output)?;
                let inactive = match y.dtype() {
                    DType::F32 => y.le_scalar(0f32)?,
                    DType::F64 => y.le_scalar(0f64)?,
                    dtype => {
                        return Err(Error::UnsupportedDTypeForOp {
                            op: "relu_backward",
                            dtype,
                        });
                    }
                };
                select(&inactive, grad, false)
            }
            Self::LogSumExp { input, dim } => {
                let p = ctx.input(input, 0)?.softmax(*dim)?;
                p.broadcast_mul(&grad.unsqueeze(*dim)?)
            }
            Self::LogSoftmax { output, dim } => {
                let p = ctx.output(output)?.exp()?;
                grad.sub(&p.broadcast_mul(&grad.sum_keepdim(*dim)?)?)
            }
            Self::MaskedSoftmax { output, mask, dim } => {
                let p = ctx.output(output)?;
                let mask = Tensor::from_saved(mask)?;
                let g = select(&mask, grad, true)?;
                let dot = g.mul(&p)?.sum_keepdim(*dim)?;
                select(&mask, &p.mul(&g.broadcast_sub(&dot)?)?, true)
            }
            Self::Softmax { output, dim } => {
                let y = ctx.output(output)?;
                let dot = grad.mul(&y)?.sum_keepdim(*dim)?;
                if grad.device().is_cuda() {
                    let cutoff = match grad.dtype() {
                        DType::F32 => f64::from(f32::MAX * f32::EPSILON / 8.),
                        _ => f64::MAX * f64::EPSILON / 8.,
                    };
                    let wide = super::cast(grad, DType::F64)?;
                    let probabilities = super::cast(&y, DType::F64)?;
                    let large = super::cast(&dot.detach(), DType::F64)?
                        .abs()?
                        .gt_scalar(cutoff)?;
                    let scale = large.where_cond(
                        &Tensor::full(0.5f64, (), grad.device())?,
                        &Tensor::full(1f64, (), grad.device())?,
                    )?;
                    let seeds = wide.broadcast_mul(&scale)?;
                    let center = probabilities.mul(&seeds)?.sum_keepdim(*dim)?;
                    let result = probabilities
                        .mul(&seeds.broadcast_sub(&center)?)?
                        .broadcast_div(&scale)?;
                    return super::cast(&result, grad.dtype());
                }
                // Below half an ulp of MAX, subtracting dot cannot overflow
                // even for a cotangent equal to the largest finite number.
                let large = dot.with_cpu_storage_inner(|data, _| {
                    Ok(match data {
                        CpuStorageRef::F32(v) => {
                            v.iter().any(|v| v.abs() > f32::MAX * f32::EPSILON / 8.)
                        }
                        CpuStorageRef::F64(v) => {
                            v.iter().any(|v| v.abs() > f64::MAX * f64::EPSILON / 8.)
                        }
                        _ => false,
                    })
                })?;
                if large {
                    // For a near-maximal weighted sum, center the seeds
                    // before reduction. All probabilities are normal here.
                    return Self::ScaledSoftmax {
                        input: y.detach().log()?.save_value("softmax_backward")?,
                        dim: *dim,
                        seed: None,
                    }
                    .apply(position, grad, ctx);
                }
                y.mul(&grad.broadcast_sub(&dot)?)
            }
            Self::ScaledSoftmax { input, dim, seed } => {
                let inner = if position == 0 { seed.as_deref() } else { None };
                if ctx.recording()
                    && let Some(inner) = inner
                {
                    // The Hessian contraction is the centered product of
                    // the two centered seeds, weighted by probabilities.
                    let p = super::cast(&ctx.input(input, 0)?, DType::F64)?.softmax(*dim)?;
                    let g = super::cast(&ctx.input(inner, 1)?, DType::F64)?;
                    let h = super::cast(grad, DType::F64)?;
                    let center = |v: &Tensor| v.broadcast_sub(&p.mul(v)?.sum_keepdim(*dim)?);
                    let product = center(&g)?.mul(&center(&h)?)?;
                    return super::cast(&p.mul(&center(&product)?)?, grad.dtype());
                }
                let result = softmax::pullback(input, *dim, grad, inner)?;
                if !ctx.recording() {
                    return Ok(result);
                }
                let x = ctx.input(input, 0)?;
                result.record([&x, grad], || {
                    Ok(VjpRule::Activation(Self::ScaledSoftmax {
                        input: input.clone(),
                        dim: *dim,
                        seed: x
                            .requires_grad()
                            .then(|| grad.save_value("softmax_backward"))
                            .transpose()?,
                    }))
                })
            }
        }
    }
}
