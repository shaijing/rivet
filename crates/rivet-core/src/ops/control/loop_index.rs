use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::LoopIndex,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::Zero,
    batching: BatchingRule::Unary,
    jet: JetRule::Zero,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Guard,
};
