use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::nonlinear::{Diagonal, SlopeContext, Source},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Exp,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::diagonal::<ExpSlope>(),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct ExpSlope;

impl Diagonal for ExpSlope {
    fn coefficient<V>(SlopeContext { read, .. }: SlopeContext<'_, V>) -> Result<V> {
        use Source::*;
        read(Output)
    }
}
