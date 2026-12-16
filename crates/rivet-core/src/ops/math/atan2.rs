use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::binary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        use crate::ir::Primitive::{Div, Neg};
        let p = crate::ops::slopes::normalized_polar(trace, operand.input)?;
        let numerator = if operand.position == 0 {
            p.x
        } else {
            trace.bind(Neg, &[&p.y])?
        };
        let unit = trace.bind(Div, &[&numerator, &p.radius])?;
        let partial = trace.bind(Div, &[&unit, &p.radius])?;
        trace.bind(Div, &[&partial, &p.scale])
    }
}
