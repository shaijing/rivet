use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Random,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Zero,
        batching: BatchingRule::Random,
        jet: JetRule::Zero,
        partial_eval: PartialEvalRule::Runtime,
        effects: EffectRule::Random,
    };
}
