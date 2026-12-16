use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::binary(JvpRule::Diagonal, JetRule::Quotient);
}

impl DiagonalRule for Rule {
    fn jet_term(
        trace: &mut JetTrace<'_, '_>,
        _: &crate::ir::Primitive,
        order: usize,
    ) -> Result<Term> {
        // Solve denominator * quotient = numerator at the requested order.
        let rest = trace.product_tail(1, order)?;
        let top = trace.term(0, order)?;
        if rest.is_none() && top.is_none() {
            return Ok(None);
        }
        let mut numerator = crate::ir::jet::dense(top, trace.primal(0))?;
        if let Some(rest) = rest {
            numerator = numerator.sub(&rest)?;
        }
        Ok(Some(numerator.div(trace.primal(1))?))
    }

    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        use crate::ir::Primitive::*;
        use Source::*;
        let numerator = if operand.position == 1 {
            trace.bind(Neg, &[&trace.read(Output)?])?
        } else {
            trace.bind(Scalar(1., operand.input.dtype), &[])?
        };
        let denominator = trace.read(Input(1))?;
        trace.bind(Div, &[&numerator, &denominator])
    }
}
