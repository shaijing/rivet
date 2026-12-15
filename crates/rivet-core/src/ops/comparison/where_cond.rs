primitive! {
    WhereCond, infer Specific, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Select, jet Chain, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::{Primitive, TensorSpec, linear::nonlinear::Source},
};

pub(crate) fn coefficient<V>(
    _op: &Primitive,
    position: usize,
    input: &TensorSpec,
    mut read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::*;
    use Source::*;
    let scalar = |n| Scalar(n, input.dtype);
    let mask = read(Input(0))?;
    let zero = bind(scalar(0.), &[])?;
    bind(if position == 1 { Ne } else { Eq }, &[&mask, &zero])
}
