pub(crate) use crate::ir::linear::nonlinear::quotient_slope as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Div,
    abstract_eval: AbstractEvalRule::Binary,
    linearize: LinearizeRule::Diagonal,
    jvp: JvpRule::Emit(|ctx| ctx.diagonal()),
    batching: BatchingRule::Binary,
    jet: JetRule::Quotient,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
