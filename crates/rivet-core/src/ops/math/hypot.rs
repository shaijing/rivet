use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::binary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        let p = crate::ops::slopes::normalized_polar(trace, operand.input)?;
        let component = if operand.position == 0 { &p.y } else { &p.x };
        trace.bind(crate::ir::Primitive::Div, &[component, &p.radius])
    }
}
