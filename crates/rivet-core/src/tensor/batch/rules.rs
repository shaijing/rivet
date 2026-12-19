//! Rules with axis-dependent parameters. All helpers below operate in the
//! parent frame on [batch, sample...] tensors, including shared operands.

use crate::tensor::batch::{BatchRule, TransformContext};
use crate::tensor::{resolve_axis, vmap::move_axis};
use crate::{
    Error, PadMode, Result, Shape, Tensor, TensorElement, TensorIndex, bind, primitives as p,
};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument { op: "vmap", reason }
}

pub(super) trait Lift: Sized {
    fn lift(self) -> Result<Self>;
}
impl Lift for Tensor {
    fn lift(self) -> Result<Self> {
        self.as_batch_tracer(0)
    }
}
impl Lift for (Tensor, Tensor) {
    fn lift(self) -> Result<Self> {
        Ok((self.0.lift()?, self.1.lift()?))
    }
}

pub(super) fn aligned<O: Lift>(
    inputs: &[&Tensor],
    broadcast_rank: Option<usize>,
    f: impl FnOnce(&[Tensor]) -> Result<O>,
) -> Result<O> {
    let operands = inputs
        .iter()
        .map(|x| Ok((x.primal()?, x.batch_dim())))
        .collect::<Result<Vec<_>>>()?;
    let size = operands
        .iter()
        .find_map(|(x, d)| d.map(|i| x.dims()[i]))
        .ok_or(Error::NoTransformScope)?;
    TransformContext::with_parent(|| {
        let values = operands
            .into_iter()
            .map(|(x, d)| {
                let mut v = match d {
                    Some(dim) => move_axis(x, dim, 0)?,
                    // Shared operands have at most sample rank. Native trailing
                    // broadcasting keeps constants independent of every vmap size.
                    None if broadcast_rank.is_some() => return Ok(x.clone()),
                    None => {
                        let mut shape = vec![size];
                        shape.extend_from_slice(x.dims());
                        x.broadcast_as(shape)?
                    }
                };
                while v.rank() < broadcast_rank.unwrap_or(0) {
                    v = v.unsqueeze(1)?;
                }
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;
        f(&values)
    })?
    .lift()
}

// Static native parameter types and output structures are checked against
// each primitive's Eager signature. The callback runs once for the batch.
macro_rules! rule {
    ($id:ident $(<$t:ident>)?, $n:literal, $ty:ty, |[$($x:ident),+], $arg:pat_param| $body:expr) => {
        impl $(<$t:TensorElement>)? BatchRule<[&Tensor;$n],$ty> for p::$id {
            fn apply_batch(self, inputs:[&Tensor;$n], $arg:$ty) -> Result<Self::Output> {
                aligned(&inputs, None, |xs| {
                    let [$($x),+] = xs else { unreachable!("fixed primitive arity") };
                    $body
                })
            }
        }
    }
}

fn sample_numel(x: &Tensor) -> Result<usize> {
    Shape::from(&x.dims()[1..]).checked_elem_count()
}

fn axis(x: &Tensor, d: usize) -> Result<usize> {
    if d >= x.rank() - 1 {
        return Err(invalid("axis outside sample rank"));
    }
    Ok(d + 1)
}

fn axes(dims: &[isize], rank: usize) -> Result<Vec<isize>> {
    dims.iter()
        .map(|&d| Ok(resolve_axis(d, rank)? as isize + 1))
        .collect()
}

fn sample_axes(x: &Tensor) -> Vec<isize> {
    (1..x.rank() as isize).collect()
}

fn expand_rank(x: &Tensor, rank: usize) -> Result<Tensor> {
    let mut v = x.clone();
    while v.rank() < rank {
        v = v.unsqueeze(1)?;
    }
    Ok(v)
}

fn broadcast_pair(x: &Tensor, y: &Tensor) -> Result<(Tensor, Tensor)> {
    let rank = x.rank().max(y.rank());
    Ok((expand_rank(x, rank)?, expand_rank(y, rank)?))
}

mod indexing;
mod products;
mod random;
mod reduction;
mod views;
