//! Functional parameter updates. Keep the entire recurrence visible to AD.
use super::rules::cast;
use crate::{DType, Error, Result, Tensor};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "sgd_step",
        reason,
    }
}

fn coefficient(value: &Tensor, param: &Tensor) -> Result<Tensor> {
    if value.rank() != 0 || !matches!(value.dtype(), DType::F32 | DType::F64) {
        return Err(invalid(
            "hyperparameters must be float32 or float64 scalars",
        ));
    }
    if !value.device().same_device(param.device()) {
        return Err(Error::DeviceMismatch);
    }
    cast(value, param.dtype())
}

fn check_like(value: &Tensor, param: &Tensor) -> Result<()> {
    if value.shape() != param.shape() || value.dtype() != param.dtype() {
        return Err(invalid(
            "gradient and velocity must match parameter shape and dtype",
        ));
    }
    if !value.device().same_device(param.device()) {
        return Err(Error::DeviceMismatch);
    }
    Ok(())
}

/// Return the updated parameter and momentum buffer, preserving graph history.
/// Weight decay is coupled to the gradient. Missing velocity starts at zero.
/// No argument or persistent gradient slot is modified.
pub fn sgd_step(
    param: &Tensor,
    gradient: &Tensor,
    learning_rate: &Tensor,
    velocity: Option<&Tensor>,
    momentum: Option<&Tensor>,
    weight_decay: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    if !matches!(param.dtype(), DType::F32 | DType::F64) {
        return Err(invalid("parameters must be float32 or float64"));
    }
    check_like(gradient, param)?;
    if let Some(v) = velocity {
        check_like(v, param)?;
    }
    let rate = coefficient(learning_rate, param)?;
    let mu = momentum.map(|v| coefficient(v, param)).transpose()?;
    let mut next = match weight_decay {
        Some(w) => gradient.add(&param.broadcast_mul(&coefficient(w, param)?)?)?,
        None if gradient.requires_grad() && !super::is_grad_enabled() => gradient.detach(),
        None => gradient.clone(),
    };
    // Never branch on a scalar's numeric value: a zero momentum or
    // learning rate can still have a nonzero hypergradient.
    if let (Some(mu), Some(v)) = (mu, velocity) {
        next = next.add(&v.broadcast_mul(&mu)?)?;
    }
    Ok((param.sub(&next.broadcast_mul(&rate)?)?, next))
}

/// Update parameter occurrences independently, including aliases. Scalar
/// hyperparameters are shared by all leaves, and accumulate their derivatives.
pub fn sgd_step_many(
    params: &[Tensor],
    gradients: &[Tensor],
    learning_rate: &Tensor,
    velocity: Option<&[Tensor]>,
    momentum: Option<&Tensor>,
    weight_decay: Option<&Tensor>,
) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
    if gradients.len() != params.len() || velocity.is_some_and(|v| v.len() != params.len()) {
        return Err(invalid(
            "expected one gradient and optional velocity per parameter",
        ));
    }
    if params.is_empty() {
        return Err(invalid("expected at least one parameter"));
    }
    let mut updated = Vec::with_capacity(params.len());
    let mut buffers = Vec::with_capacity(params.len());
    for (i, (p, g)) in params.iter().zip(gradients).enumerate() {
        let (value, buffer) = sgd_step(
            p,
            g,
            learning_rate,
            velocity.map(|v| &v[i]),
            momentum,
            weight_decay,
        )?;
        updated.push(value);
        buffers.push(buffer);
    }
    Ok((updated, buffers))
}
