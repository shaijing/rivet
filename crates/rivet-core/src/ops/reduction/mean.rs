primitive! {
    Mean, infer Specific, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Reduce, jet Linear, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::{Primitive, TensorSpec, linear::nonlinear::Source},
};

pub(crate) fn coefficient<V>(
    op: &Primitive,
    _position: usize,
    input: &TensorSpec,
    _read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::*;
    let scalar = |n| Scalar(n, input.dtype);
    let Mean(axes, _) = op else {
        unreachable!("registered primitive family")
    };
    let count = axes.iter().try_fold(1usize, |n, &axis| {
        n.checked_mul(input.shape.dims()[axis])
            .ok_or(crate::Error::ShapeElementCountOverflow)
    })?;
    bind(scalar(1. / count as f64), &[])
}
