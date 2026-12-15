use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Branch,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Branch,
        batching: BatchingRule::Branch,
        jet: JetRule::Branch,
        partial_eval: PartialEvalRule::Runtime,
        effects: EffectRule::Branch,
    };
}
