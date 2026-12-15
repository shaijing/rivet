use crate::ir::linear::nonlinear::ReductionSlope;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Max,
    abstract_eval: AbstractEvalRule::Specific,
    jvp: JvpRule::diagonal::<ReductionSlope>(),
    batching: BatchingRule::Reduce,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
