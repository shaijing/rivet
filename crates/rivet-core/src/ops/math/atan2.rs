use crate::ir::linear::nonlinear::PolarSlope;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Atan2,
    abstract_eval: AbstractEvalRule::Binary,
    jvp: JvpRule::diagonal::<PolarSlope>(),
    batching: BatchingRule::Binary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
