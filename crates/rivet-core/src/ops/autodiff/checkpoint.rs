use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Checkpoint,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Checkpoint,
        batching: BatchingRule::Checkpoint,
        jet: JetRule::Inline,
        partial_eval: PartialEvalRule::Runtime,
        effects: EffectRule::Checkpoint,
    };
}
