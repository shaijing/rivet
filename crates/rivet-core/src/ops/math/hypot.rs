pub(crate) use crate::ir::linear::nonlinear::polar_slope as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Hypot,
    abstract_eval: AbstractEvalRule::Binary,
    linearize: LinearizeRule::Diagonal,
    jvp: JvpRule::Emit(|ctx| ctx.diagonal()),
    batching: BatchingRule::Binary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
