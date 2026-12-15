use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::DeviceCopy,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::DeviceCopy,
        batching: BatchingRule::Unary,
        jet: JetRule::Linear,
        partial_eval: PartialEvalRule::Runtime,
        effects: EffectRule::Transfer,
    };
}
