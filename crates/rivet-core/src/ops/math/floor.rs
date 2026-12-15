use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Floor,
        abstract_eval: AbstractEvalRule::Preserve,
        jvp: JvpRule::Zero,
        batching: BatchingRule::Unary,
        jet: JetRule::Zero,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };
}
