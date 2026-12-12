//! First-order pullbacks evaluated once per requested input position.
//! The engine supplies an untracked upstream gradient and disables recording.
use super::graph::VjpRule;
use crate::{Error, Result, Tensor};

pub(super) fn apply(rule: &VjpRule, position: usize, grad: &Tensor) -> Result<Tensor> {
    debug_assert!(!grad.requires_grad());
    match rule {
        VjpRule::Add => Ok(grad.clone()),
        VjpRule::Mul { lhs, rhs } => {
            // Each side needs only the opposite operand. Square records two
            // edges to the same node, so the engine adds both contributions.
            let other = if position == 0 { rhs } else { lhs };
            let saved = other.as_deref().ok_or(Error::InvalidArgument {
                op: "backward",
                reason: "missing saved operand for multiplication",
            })?;
            grad.mul(&Tensor::from_saved(saved)?)
        }
        VjpRule::SumAll { input } => grad.broadcast_as(input),
    }
}
