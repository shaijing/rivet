use crate::invalid;
use rivet_core::{Result, Tensor};

#[derive(Debug, Clone, Copy)]
pub enum Reduction {
    None,
    Sum,
    Mean,
}

impl Reduction {
    fn apply(self, loss: Tensor) -> Result<Tensor> {
        match self {
            Self::None => Ok(loss),
            Self::Sum => loss.sum_all(),
            Self::Mean => loss.mean_all(),
        }
    }
}

/// Mean squared error with optional reduction and broadcastable targets.
pub fn mse_loss(input: &Tensor, target: &Tensor, reduction: Reduction) -> Result<Tensor> {
    reduction.apply(input.broadcast_sub(target)?.square()?)
}

/// Cross entropy with classes on the final axis and integer class targets.
/// Targets have the same shape as logits with the class axis removed.
pub fn cross_entropy(logits: &Tensor, target: &Tensor, reduction: Reduction) -> Result<Tensor> {
    let Some((&classes, batch_shape)) = logits.dims().split_last() else {
        return Err(invalid("cross_entropy", "logits must have a class axis"));
    };
    if classes == 0 || target.dims() != batch_shape {
        return Err(invalid(
            "cross_entropy",
            "target shape must match logits without the nonempty class axis",
        ));
    }
    let axis = batch_shape.len();
    let selected = logits
        .log_softmax(axis)?
        .gather(&target.unsqueeze(axis)?, axis)?;
    reduction.apply(selected.squeeze(axis)?.neg()?)
}

/// Absolute error with optional reduction and broadcastable targets.
pub fn l1_loss(input: &Tensor, target: &Tensor, reduction: Reduction) -> Result<Tensor> {
    reduction.apply(input.broadcast_sub(target)?.abs()?)
}
