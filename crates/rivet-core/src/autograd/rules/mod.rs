//! Reverse rules use detached values in a first-order pass. A nested pass
//! reattaches only the enclosing transform's edges to saved numeric values.
mod activation;
mod arithmetic;
mod indexing;
mod normalization;
mod shape;
mod spatial;
mod spectral;
mod unary;

pub(crate) use activation::ActivationRule;
pub(crate) use arithmetic::{ArithmeticRule, sum_to_shape};
pub(crate) use indexing::IndexRule;
pub(crate) use normalization::NormRule;
pub(crate) use shape::ShapeRule;
pub(crate) use spatial::SpatialRule;
pub(crate) use spectral::SpectralRule;
pub(crate) use unary::{LocalOp, UnaryRule};

use super::graph::{Node, NodeKind, ProductOp, SavedTensor, VjpRule};
use crate::{Error, Result, Tensor};

struct Context<'a>(&'a Node);

impl Context<'_> {
    fn input(&self, saved: &SavedTensor, position: usize) -> Result<Tensor> {
        let value = Tensor::from_saved(saved)?;
        let NodeKind::Op { inputs, .. } = &self.0.kind else {
            unreachable!()
        };
        Ok(
            match Node::project(&inputs[position], self.0.layer.parent) {
                Some(edge) => value.with_history(Some(edge)),
                None => value,
            },
        )
    }

    fn output(&self, saved: &SavedTensor) -> Result<Tensor> {
        let value = Tensor::from_saved(saved)?;
        Ok(match &self.0.outer {
            Some(edge) => value.with_history(Some(edge.clone())),
            None => value,
        })
    }
}

pub(super) fn apply(node: &Node, rule: &VjpRule, position: usize, grad: &Tensor) -> Result<Tensor> {
    let ctx = Context(node);
    if node.layer.parent != 0
        && matches!(
            rule,
            VjpRule::Index(_) | VjpRule::Norm(_) | VjpRule::Spectral(_) | VjpRule::Spatial(_)
        )
    {
        return Err(Error::Autograd(super::AutogradError {
            kind: super::AutogradErrorKind::HigherOrderUnsupported,
            op: "grad",
            dtype: grad.dtype(),
            reason: "indexing, feature normalization, spatial and spectral rules currently support first derivatives only".into(),
        }));
    }
    match rule {
        VjpRule::Unary(rule) => rule.apply(grad, &ctx),
        VjpRule::Scale(0.) => grad.zeros_like(),
        VjpRule::Scale(scale) => grad.affine(*scale, 0.),
        VjpRule::Activation(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Index(rule) => rule.apply(position, grad),
        VjpRule::Norm(rule) => rule.apply(position, grad),
        VjpRule::Spectral(rule) => rule.apply(position, grad),
        VjpRule::Spatial(rule) => rule.apply(position, grad),
        VjpRule::Add => Ok(grad.clone()),
        VjpRule::Arithmetic(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Shape(rule) => rule.apply(position, grad),
        VjpRule::Product { lhs, rhs, op } => {
            // Each side needs only the opposite operand. Square records two
            // edges to the same node, so the engine adds both contributions.
            let other = if position == 0 { rhs } else { lhs };
            let saved = other.as_deref().ok_or(Error::InvalidArgument {
                op: "backward",
                reason: "missing saved operand for multiplication",
            })?;
            let other = ctx.input(saved, 1 - position)?;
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
