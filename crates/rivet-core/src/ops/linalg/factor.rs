use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Factor,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Factor,
        batching: BatchingRule::Unary,
        jet: JetRule::Unsupported,
        partial_eval: PartialEvalRule::Runtime,
        effects: EffectRule::Pure,
    };
}
