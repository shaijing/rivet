use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Ne,
    abstract_eval: AbstractEvalRule::Binary,
    jvp: JvpRule::Zero,
    batching: BatchingRule::Binary,
    jet: JetRule::Zero,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
