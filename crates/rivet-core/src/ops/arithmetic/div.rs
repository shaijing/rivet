use crate::ir::linear::nonlinear::QuotientSlope;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Div,
    abstract_eval: AbstractEvalRule::Binary,
    jvp: JvpRule::diagonal::<QuotientSlope>(),
    batching: BatchingRule::Binary,
    jet: JetRule::Quotient,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
