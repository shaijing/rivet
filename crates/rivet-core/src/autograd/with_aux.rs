//! Auxiliary data for single-trace transforms. Split the callback result
//! before tracing output leaves so even aliased diagnostics have no seeds.
use super::{
    DetachAux, Linearization, MultiPullback, hessian_outputs, hvp_many, jacfwd_many, jacrev_many,
    jvp_many, linearize_many, vjp_many,
};
use crate::{Error, Result, Tensor};

type Blocks = Vec<Vec<Tensor>>;

/// Apply a single-trace transform to the primary output of `f`, and return
/// its result together with the detached auxiliary data. The transform
/// must invoke its callback exactly once on success. Neither the callback
/// nor the auxiliary data needs to implement Clone or have a static lifetime.
///
/// The same adapter works on slices, individual tensors and parameter trees.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::{Tree, jvp_tree, transform_with_aux}};
/// let x = Tree::Leaf(Tensor::full(2f64, (), &Device::Cpu)?);
/// let d = Tree::Leaf(Tensor::full(3f64, (), &Device::Cpu)?);
/// let ((_, action), diagnostic) = transform_with_aux(
///     |p: &Tree| {
///         let Tree::Leaf(t) = p else { unreachable!() };
///         Ok((Tree::Leaf(t.square()?), t.clone()))
///     },
///     |primary| jvp_tree(primary, x, &d),
/// )?;
/// let Tree::Leaf(dy) = action else { unreachable!() };
/// assert_eq!(dy.to_scalar::<f64>()?, 12.);
/// assert!(!diagnostic.requires_grad());
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn transform_with_aux<I: ?Sized, O, A: DetachAux, R>(
    f: impl FnOnce(&I) -> Result<(O, A)>,
    transform: impl FnOnce(&mut dyn FnMut(&I) -> Result<O>) -> Result<R>,
) -> Result<(R, A)> {
    let mut callback = Some(f);
    let mut auxiliary = None;
    let result = transform(&mut |args| {
        let evaluate = callback.take().ok_or(Error::InvalidArgument {
            op: "transform_with_aux",
            reason: "the transform already evaluated its callback",
        })?;
        let (primary, aux) = evaluate(args)?;
        auxiliary = Some(aux.detach_aux());
        Ok(primary)
    })?;
    let auxiliary = auxiliary.ok_or(Error::InvalidArgument {
        op: "transform_with_aux",
        reason: "the transform did not evaluate its callback",
    })?;
    Ok((result, auxiliary))
}

/// Return primary values, their reusable pullback and detached diagnostics.
/// The pullback accepts one seed per primary output.
pub fn vjp_many_with_aux<A: DetachAux>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
) -> Result<(Vec<Tensor>, MultiPullback, A)> {
    let ((values, pullback), aux) = transform_with_aux(f, |primary| vjp_many(primary, inputs))?;
    Ok((values, pullback, aux))
}

/// Return primary values, their reusable tangent map and detached diagnostics.
pub fn linearize_many_with_aux<A: DetachAux>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
) -> Result<(Vec<Tensor>, Linearization, A)> {
    let ((values, linear), aux) = transform_with_aux(f, |primary| linearize_many(primary, inputs))?;
    Ok((values, linear, aux))
}

/// Return primary values, one tangent per primary output and detached diagnostics.
pub fn jvp_many_with_aux<A: DetachAux>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
    directions: &[Tensor],
) -> Result<(Vec<Tensor>, Vec<Tensor>, A)> {
    let ((values, tangents), aux) =
        transform_with_aux(f, |primary| jvp_many(primary, inputs, directions))?;
    Ok((values, tangents, aux))
}

/// Reverse Jacobian blocks in output-input order, plus detached diagnostics.
pub fn jacrev_many_with_aux<A: DetachAux>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
    chunk_size: usize,
) -> Result<(Blocks, A)> {
    transform_with_aux(f, |primary| jacrev_many(primary, inputs, chunk_size))
}

/// Forward Jacobian blocks in output-input order, plus detached diagnostics.
pub fn jacfwd_many_with_aux<A: DetachAux>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
    chunk_size: usize,
) -> Result<(Blocks, A)> {
    transform_with_aux(f, |primary| jacfwd_many(primary, inputs, chunk_size))
}

/// Hessian blocks in output-input-input order, plus detached diagnostics.
/// Only primary outputs count toward the dense Hessian result budget.
pub fn hessian_outputs_with_aux<A: DetachAux>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
    chunk_size: usize,
    max_bytes: usize,
) -> Result<(Vec<Blocks>, A)> {
    transform_with_aux(f, |primary| {
        hessian_outputs(primary, inputs, chunk_size, max_bytes)
    })
}

/// Hessian-vector product of a scalar objective, plus detached diagnostics.
pub fn hvp_many_with_aux<A: DetachAux>(
    f: impl FnOnce(&[Tensor]) -> Result<(Tensor, A)>,
    inputs: &[Tensor],
    directions: &[Tensor],
) -> Result<(Vec<Tensor>, A)> {
    transform_with_aux(f, |primary| hvp_many(primary, inputs, directions))
}
