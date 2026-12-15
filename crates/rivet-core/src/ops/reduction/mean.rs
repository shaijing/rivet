use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{
        Primitive,
        linear::nonlinear::{Diagonal, SlopeContext},
    },
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Mean,
    abstract_eval: AbstractEvalRule::Specific,
    jvp: JvpRule::diagonal::<MeanSlope>(),
    batching: BatchingRule::Reduce,
    jet: JetRule::Linear,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct MeanSlope;

impl Diagonal for MeanSlope {
    fn coefficient<V>(
        SlopeContext {
            op, input, bind, ..
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        let scalar = |n| Scalar(n, input.dtype);
        let Mean(axes, _) = op else {
            unreachable!("registered primitive family")
        };
        let count = axes.iter().try_fold(1usize, |n, &axis| {
            n.checked_mul(input.shape.dims()[axis])
                .ok_or(crate::Error::ShapeElementCountOverflow)
        })?;
        bind(scalar(1. / count as f64), &[])
    }
}
