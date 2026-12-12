//! First-order rules for masked selection, pointwise functions and softmax.
use crate::autograd::graph::SavedTensor;
use crate::{DType, Error, Result, Tensor};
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
                y.mul(&grad.broadcast_sub(&dot)?)
            }
        }
    }
}
