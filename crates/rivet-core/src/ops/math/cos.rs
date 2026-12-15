use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{
        Primitive,
        linear::nonlinear::{Diagonal, SlopeContext, Source},
    },
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Cos,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::diagonal::<CosSlope>(),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct CosSlope;

impl Diagonal for CosSlope {
    fn coefficient<V>(SlopeContext { read, bind, .. }: SlopeContext<'_, V>) -> Result<V> {
        use Primitive::*;
        use Source::*;
        let sin = bind(Sin, &[&read(Input(0))?])?;
        bind(Neg, &[&sin])
    }
}
