use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Guard,
        batching: BatchingRule::Guard,
        jet: JetRule::Guard,
        partial_eval: PartialEvalRule::Runtime,
        effects: EffectRule::Guard,
    };
}
