//! First-order rules for masked selection, pointwise functions and softmax.
use crate::autograd::graph::SavedTensor;
use crate::{DType, Error, Result, Tensor};
use std::sync::Arc;

#[derive(Debug)]
pub(crate) enum ActivationRule {
    Where(Arc<SavedTensor>),
    Exp(Arc<SavedTensor>),
    Log(Arc<SavedTensor>),
    Relu(Arc<SavedTensor>),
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
    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        if grad.elem_count() == 0 {
            return Ok(grad.clone());
        }
        match self {
            // The two branch inputs already have broadcast nodes which
            // restore their original shapes after this selection.
            Self::Where(mask) => select(&Tensor::from_saved(mask)?, grad, position == 0),
            Self::Exp(output) => grad.mul(&Tensor::from_saved(output)?),
            Self::Log(input) => grad.div(&Tensor::from_saved(input)?),
            Self::Relu(output) => {
                let y = Tensor::from_saved(output)?;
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
            Self::Softmax { output, dim } => {
                let y = Tensor::from_saved(output)?;
                let dot = grad.mul(&y)?.sum_keepdim(*dim)?;
                y.mul(&grad.broadcast_sub(&dot)?)
            }
        }
    }
}
