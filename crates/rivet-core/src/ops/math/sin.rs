use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{
        Primitive,
        linear::nonlinear::{Diagonal, SlopeContext, Source},
    },
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Sin,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::diagonal::<SinSlope>(),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct SinSlope;

impl Diagonal for SinSlope {
    fn coefficient<V>(SlopeContext { read, bind, .. }: SlopeContext<'_, V>) -> Result<V> {
        use Primitive::*;
        use Source::*;
        bind(Cos, &[&read(Input(0))?])
    }
}
