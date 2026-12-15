use crate::ir::linear::Bilinear;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Matmul,
        abstract_eval: AbstractEvalRule::Matrix,
        jvp: JvpRule::Bilinear(Bilinear::Matmul),
        batching: BatchingRule::Matrix,
        jet: JetRule::Product,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };
}
