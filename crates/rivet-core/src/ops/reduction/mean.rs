use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Mean,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Diagonal,
        batching: BatchingRule::Reduce,
        jet: JetRule::Linear,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn coefficient<T: Trace>(
        trace: &mut T,
        Operand { op, input, .. }: Operand<'_>,
    ) -> Result<T::Value> {
        use Primitive::*;
        let scalar = |n| Scalar(n, input.dtype);
        let Mean(axes, _) = op else {
            unreachable!("registered primitive family")
        };
        let count = axes.iter().try_fold(1usize, |n, &axis| {
            n.checked_mul(input.shape.dims()[axis])
                .ok_or(crate::Error::ShapeElementCountOverflow)
        })?;
        trace.bind(scalar(1. / count as f64), &[])
    }
}
