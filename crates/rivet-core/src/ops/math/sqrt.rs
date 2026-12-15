use crate::ir::linear::nonlinear::QuotientSlope;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Sqrt,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::diagonal::<QuotientSlope>(),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
