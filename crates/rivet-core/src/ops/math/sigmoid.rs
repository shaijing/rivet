pub(crate) use crate::ir::linear::nonlinear::sigmoid_slope as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Sigmoid,
    abstract_eval: AbstractEvalRule::Preserve,
    linearize: LinearizeRule::Diagonal,
    jvp: JvpRule::Emit(|ctx| ctx.diagonal()),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
