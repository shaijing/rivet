use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Custom,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Custom,
        batching: BatchingRule::Custom,
        jet: JetRule::Custom,
        partial_eval: PartialEvalRule::Runtime,
        effects: EffectRule::Pure,
    };
}
