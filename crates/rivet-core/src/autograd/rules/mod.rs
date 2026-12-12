//! Reverse rules use detached values in a first-order pass. A nested pass
//! reattaches only the enclosing transform's edges to saved numeric values.
mod activation;
mod advanced;
mod affine;
mod arithmetic;
mod dense;
mod extreme;
mod grid;
mod indexing;
mod interpolation;
mod mask;
mod normalization;
mod ordering;
mod padding;
mod shape;
mod spatial;
mod spectral;
mod statistics;
mod structured;
mod unary;
mod vector;

pub(crate) use activation::ActivationRule;
pub(crate) use advanced::AdvancedRule;
pub(crate) use affine::AffineRule;
pub(crate) use arithmetic::{ArithmeticRule, sum_to_shape};
pub(crate) use dense::DenseRule;
pub(crate) use extreme::ExtremeRule;
pub(crate) use grid::GridRule;
pub(crate) use indexing::IndexRule;
pub(crate) use interpolation::InterpolationRule;
pub(crate) use mask::MaskRule;
pub(crate) use normalization::NormRule;
pub(super) use normalization::cast;
pub(crate) use ordering::OrderingRule;
pub(crate) use padding::PaddingRule;
pub(crate) use shape::ShapeRule;
pub(crate) use spatial::SpatialRule;
pub(crate) use spectral::SpectralRule;
pub(crate) use statistics::StatisticsRule;
pub(crate) use structured::StructuredRule;
pub(crate) use unary::{LocalOp, UnaryRule};
pub(crate) use vector::VectorRule;

use super::graph::{Node, NodeKind, ProductOp, SavedTensor, VjpRule};
use crate::{Error, Result, Tensor};

struct Context<'a>(&'a Node, bool);

impl Context<'_> {
    fn recording(&self) -> bool {
        self.1 || !self.0.layer.parent.is_eager() || self.0.in_query()
    }

    fn input(&self, saved: &SavedTensor, position: usize) -> Result<Tensor> {
        let value = Tensor::from_saved(saved)?;
        let NodeKind::Op { inputs, .. } = &self.0.kind else {
            unreachable!()
        };
        Ok(match self.0.project_operand(&inputs[position]) {
            Some(edge) => value.with_history(Some(edge)),
            None => value,
        })
    }

    fn output(&self, saved: &SavedTensor) -> Result<Tensor> {
        let value = Tensor::from_saved(saved)?;
        Ok(match self.0.project_result() {
            Some(edge) => value.with_history(Some(edge)),
            None => value,
        })
    }
}

pub(super) fn apply(node: &Node, rule: &VjpRule, position: usize, grad: &Tensor) -> Result<Tensor> {
    // A linearization made outside this scope can still receive an
    // active direction or cotangent from the caller.
    let ctx = Context(node, grad.requires_grad());
    match rule {
        VjpRule::Linearized(trace) => apply(node, &trace.0, position, grad),
        VjpRule::Compiled(_) => unreachable!("compiled adjoints are evaluated jointly"),
        VjpRule::Mixed(rule) => rule.apply(node, position, grad),
        VjpRule::Checkpoint(_) if node.in_query() => {
            Err(super::query::unsupported("checkpoint", grad.dtype()))
        }
        VjpRule::Checkpoint(rule) => rule.apply(node, grad),
        VjpRule::Custom(rule) => {
            rule.apply(grad)?
                .into_iter()
                .nth(position)
                .ok_or(Error::InvalidArgument {
                    op: "custom_vjp",
                    reason: "missing gradient position",
                })
        }
        VjpRule::Extreme(rule) => rule.apply(position, grad),
        VjpRule::Ordering(rule) => rule.apply(grad),
        VjpRule::Vector(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Statistics(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Mask(rule) => rule.apply(grad),
        VjpRule::Padding(rule) => rule.apply(position, grad),
        VjpRule::Advanced(rule) => rule.apply(position, grad),
        VjpRule::Affine(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Dense(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Structured(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Grid(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Interpolation(rule) => rule.apply(grad),
        VjpRule::Unary(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Scale(0.) => grad.zeros_like(),
        VjpRule::Scale(scale) => grad.affine(*scale, 0.),
        VjpRule::Activation(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Index(rule) => rule.apply(position, grad),
        VjpRule::Norm(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Spectral(rule) => rule.apply(position, grad, &ctx),
        VjpRule::Spatial(rule) => rule.apply(position, grad, &ctx),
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
            }
        }
        VjpRule::Direct(tape) => tape.execute(node, position, grad, grad.shape(), true),
    }
}

pub(super) fn project_input(node: &Node, saved: &SavedTensor, position: usize) -> Result<Tensor> {
    Context(node, false).input(saved, position)
}

pub(super) fn project_output(node: &Node, saved: &SavedTensor) -> Result<Tensor> {
    Context(node, false).output(saved)
}
