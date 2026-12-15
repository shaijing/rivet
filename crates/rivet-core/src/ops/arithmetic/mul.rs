use crate::ir::linear::Bilinear;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Mul,
        abstract_eval: AbstractEvalRule::Binary,
        jvp: JvpRule::Bilinear(Bilinear::Mul),
        batching: BatchingRule::Binary,
        jet: JetRule::Product,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };
}
