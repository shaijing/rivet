use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Less,
        abstract_eval: AbstractEvalRule::Binary,
        jvp: JvpRule::Zero,
        batching: BatchingRule::Binary,
        jet: JetRule::Zero,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };
}
