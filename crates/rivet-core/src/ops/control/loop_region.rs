use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Loop,
    abstract_eval: AbstractEvalRule::Specific,
    jvp: JvpRule::Loop,
    batching: BatchingRule::Loop,
    jet: JetRule::Unsupported,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Loop,
};
