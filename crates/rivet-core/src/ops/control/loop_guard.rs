use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::LoopGuard,
    abstract_eval: AbstractEvalRule::Specific,
    jvp: JvpRule::Guard,
    batching: BatchingRule::Guard,
    jet: JetRule::Guard,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Guard,
};
