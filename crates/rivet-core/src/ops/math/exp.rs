primitive! {
    Exp, infer Preserve, jvp Diagonal => emit(|ctx| ctx.diagonal()),
    batch Unary, jet Chain, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::{Primitive, TensorSpec, linear::nonlinear::Source},
};

pub(crate) fn coefficient<V>(
    _op: &Primitive,
    _position: usize,
    _input: &TensorSpec,
    mut read: impl FnMut(Source) -> Result<V>,
    _bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Source::*;
    read(Output)
}
