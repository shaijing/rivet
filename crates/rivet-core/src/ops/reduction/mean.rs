use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::reduction(JvpRule::Diagonal, JetRule::Linear);
}

impl DiagonalRule for Rule {
    fn partial(op: &crate::ir::Primitive, _: usize) -> Partial<'_> {
        let crate::ir::Primitive::Mean(axes, keep) = op else {
            unreachable!("registered primitive family")
        };
        Partial::SumThenScale(axes, *keep)
    }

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

batch_reduction!(Mean);
