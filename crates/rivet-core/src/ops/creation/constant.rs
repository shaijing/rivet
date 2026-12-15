use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Constant,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Zero,
        batching: BatchingRule::Shared,
        jet: JetRule::Zero,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };
}
