use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::reduction(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn partial(op: &crate::ir::Primitive, _: usize) -> Partial<'_> {
        let crate::ir::Primitive::Min(axes, keep) = op else {
            unreachable!("registered primitive family")
        };
        Partial::ScaleThenSum(axes, *keep)
    }

    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        crate::ops::slopes::reduction_slope(trace, operand)
    }
}

batch_reduction!(Min);
