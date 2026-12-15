use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{Primitive, TensorSpec, linear::nonlinear::Source},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Exp,
    abstract_eval: AbstractEvalRule::Preserve,
    linearize: LinearizeRule::Diagonal,
    jvp: JvpRule::Emit(|ctx| ctx.diagonal()),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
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
