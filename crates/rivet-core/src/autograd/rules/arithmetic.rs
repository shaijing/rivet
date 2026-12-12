//! Elementwise reverse rules. Broadcasting is a separate view operation,
//! so the binary rules always receive inputs of the same logical shape.
use crate::autograd::graph::SavedTensor;
use crate::{Error, Result, Shape, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum ArithmeticRule {
    Broadcast(Shape),
    Neg,
    Power {
        base: Arc<SavedTensor>,
        exponent: Arc<SavedTensor>,
    },
    Sub,
    Div {
        numerator: Option<Arc<SavedTensor>>,
        denominator: Arc<SavedTensor>,
    },
}

impl ArithmeticRule {
    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &super::Context<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Broadcast(shape) => sum_to_shape(grad, shape),
            Self::Sub if position == 0 => Ok(grad.clone()),
            Self::Sub | Self::Neg => grad.neg(),
            Self::Power { base, exponent } => {
                let x = ctx.input(base, 0)?;
                if exponent.storage.dtype().is_int() {
                    // Preserve integer parity, including beyond the F32 exact range.
                    let n = Tensor::from_saved(exponent)?.to_dtype(crate::DType::I64)?;
                    let min = n.eq_scalar(i64::from(i32::MIN))?;
                    // Do not evaluate x^(-1) at n=0 or divide by x on
                    // inactive lanes. A later VJP would see 0 * infinity.
                    let zero = n.eq_scalar(0i64)?;
                    let keep = min.logical_or(&zero)?;
                    let lower = keep.where_cond(&n, &n.sub_scalar(1i64)?)?;
                    let power = x.powi(&lower)?;
                    let denominator = min.where_cond(&x, &x.ones_like()?)?;
                    let factor = power.div(&denominator)?;
                    let dx = grad.mul(&n.to_dtype(x.dtype())?)?.mul(&factor)?;
                    return zero.where_cond(&dx.zeros_like()?, &dx);
                }
                let n = ctx.input(exponent, 1)?;
                let zero = n.zeros_like()?;
                if position == 0 {
                    let singular = n.eq(&zero)?.logical_and(&x.eq(&zero)?)?;
                    let lower = singular.where_cond(&zero, &n.affine(1., -1.)?)?;
                    let dx = grad.mul(&n)?.mul(&x.pow(&lower)?)?;
                    singular.where_cond(&zero, &dx)
                } else {
                    let at_zero = x.eq(&zero)?.logical_and(&n.gt(&zero)?)?;
                    let positive = at_zero.where_cond(&x.ones_like()?, &x)?;
                    let dn = grad.mul(&positive.pow(&n)?)?.mul(&positive.log()?)?;
                    at_zero.where_cond(&zero, &dn)
                }
            }
            Self::Div {
                numerator,
                denominator,
            } => {
                let y = ctx.input(denominator, 1)?;
                if position == 0 {
                    return grad.div(&y);
                }
                let x = ctx.input(
                    numerator.as_deref().ok_or(Error::InvalidArgument {
                        op: "backward",
                        reason: "missing numerator for division",
                    })?,
                    0,
                )?;
                // -g * ((x / y) / y) avoids overflow/underflow from squaring y.
                grad.neg()?.mul(&x.div(&y)?.div(&y)?)
            }
        }
    }
}

/// Undo a broadcast by reducing leading axes and expanded singleton axes.
pub(crate) fn sum_to_shape(grad: &Tensor, shape: &Shape) -> Result<Tensor> {
    if grad.shape() == shape {
        return Ok(grad.clone());
    }
    let invalid = || Error::InvalidBroadcast {
        lhs: shape.dims().to_vec(),
        rhs: grad.dims().to_vec(),
    };
    let leading = grad.rank().checked_sub(shape.rank()).ok_or_else(invalid)?;
    let mut axes = Vec::new();
    for (axis, &expanded) in grad.dims().iter().enumerate() {
        if axis >= leading {
            let original = shape.dims()[axis - leading];
            if original == expanded {
                continue;
            }
            if original != 1 {
                return Err(invalid());
            }
        }
        axes.push(axis as isize);
    }
    // In particular, expanding a 1 to a 0 contributes zero at the original
    // position. Avoid an empty reduction with very large inactive dimensions.
    if grad.elem_count() == 0 {
        return Tensor::zeros(shape, grad.dtype(), grad.device());
    }
    grad.sum_dims(&axes, true)?.reshape(shape)
}
