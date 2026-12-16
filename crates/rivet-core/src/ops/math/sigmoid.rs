use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn jet_coefficient(trace: &mut JetTrace<'_, '_>, _: Operand<'_>) -> Result<usize> {
        use crate::ir::Primitive::{Mul, Neg};
        // Evaluate the complement as sigmoid(-x) to retain the tail.
        // Its positive-order coefficients are exactly -sigmoid(x)_k.
        let complement = trace.primal(0).neg()?.sigmoid()?;
        let other = trace.seed_unary(Neg, complement);
        let output = trace.read(Source::Output)?;
        trace.bind(Mul, &[&output, &other])
    }

    fn coefficient<T: Trace>(trace: &mut T, _: Operand<'_>) -> Result<T::Value> {
        let x = trace.read(Source::Input(0))?;
        crate::ops::slopes::sigmoid_slope(trace, x)
    }
}
