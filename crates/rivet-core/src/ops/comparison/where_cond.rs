use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{
        Primitive,
        linear::nonlinear::{Diagonal, Partial, SlopeContext, Source},
    },
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::WhereCond,
    abstract_eval: AbstractEvalRule::Specific,
    jvp: JvpRule::diagonal::<WhereCondSlope>(),
    batching: BatchingRule::Select,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct WhereCondSlope;

impl Diagonal for WhereCondSlope {
    fn partial(_: &Primitive, position: usize) -> Partial {
        if position == 0 {
            Partial::Zero
        } else {
            Partial::Scale
        }
    }

    fn coefficient<V>(
        SlopeContext {
            position,
            input,
            read,
            bind,
            ..
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
        let mask = read(Input(0))?;
        let zero = bind(scalar(0.), &[])?;
        bind(if position == 1 { Ne } else { Eq }, &[&mask, &zero])
    }
}
