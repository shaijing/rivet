use crate::ir::linear::nonlinear::SigmoidSlope;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Sigmoid,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::diagonal::<SigmoidSlope>(),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
