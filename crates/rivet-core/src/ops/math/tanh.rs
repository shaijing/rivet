use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        use crate::ir::Primitive::{Add, Mul, Scalar};
        // tanh(x) = 2 * sigmoid(2*x) - 1.
        let x = trace.read(Source::Input(0))?;
        let z = trace.bind(Add, &[&x, &x])?;
        let slope = crate::ops::slopes::sigmoid_slope(trace, z)?;
        let four = trace.bind(Scalar(4., operand.input.dtype), &[])?;
        trace.bind(Mul, &[&slope, &four])
    }
}
