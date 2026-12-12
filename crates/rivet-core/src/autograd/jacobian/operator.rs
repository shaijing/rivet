//! Matrix-free derivative operators. The plans retain primal residuals,
//! never a basis, dense derivative matrix or user function.
use super::{Fallible, core, gradient, nested};
use crate::{
    Error, Result, Tensor,
    autograd::{Linearization, try_jvp_many, try_linearize_many},
};

/// Construct a reusable J and Jᵀ operator at the given point.
pub fn try_jacobian_operator_many<F, E>(f: F, inputs: &[Tensor]) -> Fallible<Linearization, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    try_linearize_many(f, inputs).map(|(_, map)| map)
}

pub fn jacobian_operator_many<F>(f: F, inputs: &[Tensor]) -> Result<Linearization>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_jacobian_operator_many(f, inputs).map_err(core)
}

pub fn jacobian_operator<F>(f: F, input: &Tensor) -> Result<Linearization>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    jacobian_operator_many(|p| Ok(vec![f(&p[0])?]), std::slice::from_ref(input))
}

/// Linearize the gradient once. Each subsequent call propagates one
/// Hessian-vector product without re-evaluating the scalar objective.
pub fn try_hessian_operator_many<F, E>(f: F, inputs: &[Tensor]) -> Fallible<Linearization, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Tensor, E>,
{
    try_jacobian_operator_many(|xs| gradient(f, xs, "hessian_operator"), inputs).map_err(nested)
}

pub fn hessian_operator_many<F>(f: F, inputs: &[Tensor]) -> Result<Linearization>
where
    F: FnOnce(&[Tensor]) -> Result<Tensor>,
{
    try_hessian_operator_many(f, inputs).map_err(core)
}

pub fn hessian_operator<F>(f: F, input: &Tensor) -> Result<Linearization>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    hessian_operator_many(|p| f(&p[0]), std::slice::from_ref(input))
}

/// Contract the derivative tensor with one direction per derivative
/// order. Directions are constant with respect to the local arguments,
/// but may themselves be functions of an enclosing transform's inputs.
pub fn try_directional_many<F, E>(
    f: F,
    inputs: &[Tensor],
    directions: &[Vec<Tensor>],
) -> Fallible<Vec<Tensor>, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    contract(f, inputs, directions)
}

fn contract<F, E, D: AsRef<[Tensor]>>(
    f: F,
    inputs: &[Tensor],
    directions: &[D],
) -> Fallible<Vec<Tensor>, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    let Some((last, rest)) = directions.split_last() else {
        return Err(Error::InvalidArgument {
            op: "directional_derivative",
            reason: "expected at least one direction",
        }
        .into());
    };
    let d = last.as_ref();
    if d.len() != inputs.len() {
        return Err(Error::InvalidArgument {
            op: "directional_derivative",
            reason: "each direction must match the input count",
        }
        .into());
    }
    let (_, tangents) = if rest.is_empty() {
        try_jvp_many(f, inputs, d)?
    } else {
        try_jvp_many(|xs| contract(f, xs, rest), inputs, d).map_err(nested)?
    };
    Ok(tangents)
}

pub fn directional_many<F>(
    f: F,
    inputs: &[Tensor],
    directions: &[Vec<Tensor>],
) -> Result<Vec<Tensor>>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_directional_many(f, inputs, directions).map_err(core)
}

/// Return Dⁿf(x)[v₁,…,vₙ] with n inferred from the slice length.
pub fn directional_derivative<F>(f: F, input: &Tensor, directions: &[Tensor]) -> Result<Tensor>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let dirs = directions
        .iter()
        .map(std::slice::from_ref)
        .collect::<Vec<_>>();
    let mut output = contract(
        |xs| Ok(vec![f(&xs[0])?]),
        std::slice::from_ref(input),
        &dirs,
    )
    .map_err(core)?;
    Ok(output.remove(0))
}
