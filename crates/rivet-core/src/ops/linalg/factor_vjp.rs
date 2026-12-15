use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::FactorVjp,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::FirstOrder,
        batching: BatchingRule::Factor,
        jet: JetRule::Unsupported,
        partial_eval: PartialEvalRule::Runtime,
        effects: EffectRule::Pure,
    };
}
