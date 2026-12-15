use crate::ir::linear::nonlinear::ExtremaSlope;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Minimum,
    abstract_eval: AbstractEvalRule::Binary,
    jvp: JvpRule::diagonal::<ExtremaSlope>(),
    batching: BatchingRule::Binary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
