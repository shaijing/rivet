use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);

    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        crate::ir::linear::nonlinear::quotient_slope(trace, operand)
    }
}
