use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        use crate::ir::Primitive::*;
        use Source::*;
        let numerator = trace.bind(Scalar(1., operand.input.dtype), &[])?;
        let denominator = trace.read(Input(0))?;
        trace.bind(Div, &[&numerator, &denominator])
    }
}
