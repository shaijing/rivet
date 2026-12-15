primitive! {
    Powf, infer Preserve, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Unary, jet Chain, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::{Primitive, TensorSpec, linear::nonlinear::Source},
};

pub(crate) fn coefficient<V>(
    op: &Primitive,
    _position: usize,
    input: &TensorSpec,
    mut read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::*;
    use Source::*;
    let scalar = |n| Scalar(n, input.dtype);
    let Powf(p) = op else {
        unreachable!("registered primitive family")
    };
    if matches!(p, 0. | 1.) {
        return bind(scalar(*p), &[]);
    }
    let scale = bind(scalar(*p), &[])?;
    let power = bind(Powf(*p - 1.), &[&read(Input(0))?])?;
    bind(Mul, &[&scale, &power])
}
