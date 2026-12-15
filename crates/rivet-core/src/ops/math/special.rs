primitive! {
    Special, infer Preserve, jvp Diagonal => emit(|ctx| ctx.diagonal()),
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
    read: impl FnMut(Source) -> Result<V>,
    bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::*;
    let Special(function) = op else {
        unreachable!("registered primitive family")
    };
    crate::ir::linear::special::slope(*function, input.dtype, read, bind)
}
