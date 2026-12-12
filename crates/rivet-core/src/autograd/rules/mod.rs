//! First-order pullbacks evaluated once per requested input position.
//! The engine supplies an untracked upstream gradient and disables recording.
mod activation;
mod arithmetic;
mod indexing;
mod normalization;
mod shape;

pub(crate) use activation::ActivationRule;
pub(crate) use arithmetic::{ArithmeticRule, sum_to_shape};
pub(crate) use indexing::IndexRule;
pub(crate) use normalization::NormRule;
pub(crate) use shape::ShapeRule;

use super::graph::{ProductOp, VjpRule};
use crate::{Error, Result, Tensor};

pub(super) fn apply(rule: &VjpRule, position: usize, grad: &Tensor) -> Result<Tensor> {
    debug_assert!(!grad.requires_grad());
    match rule {
        VjpRule::Activation(rule) => rule.apply(position, grad),
        VjpRule::Index(rule) => rule.apply(position, grad),
        VjpRule::Norm(rule) => rule.apply(position, grad),
        VjpRule::Add => Ok(grad.clone()),
        VjpRule::Arithmetic(rule) => rule.apply(position, grad),
        VjpRule::Shape(rule) => rule.apply(position, grad),
        VjpRule::Product { lhs, rhs, op } => {
            // Each side needs only the opposite operand. Square records two
            // edges to the same node, so the engine adds both contributions.
            let other = if position == 0 { rhs } else { lhs };
            let saved = other.as_deref().ok_or(Error::InvalidArgument {
                op: "backward",
                reason: "missing saved operand for multiplication",
            })?;
            let other = Tensor::from_saved(saved)?;
            match op {
                ProductOp::Dot => grad.broadcast_mul(&other),
                ProductOp::Matmul => {
                    // Batch expansion, vector promotion and squeezing are
                    // separate view nodes. Their VJPs restore the input shapes.
                    let t = other.t()?;
                    let (a, b) = if position == 0 {
                        (grad, &t)
                    } else {
                        (&t, grad)
                    };
                    if a.rank() == 2 {
                        a.matmul(b)
                    } else {
                        a.broadcast_matmul(b)
                    }
                }
                ProductOp::Mul => grad.mul(&other),
            }
        }
        VjpRule::SumAll { input } => grad.broadcast_as(input),
    }
}
