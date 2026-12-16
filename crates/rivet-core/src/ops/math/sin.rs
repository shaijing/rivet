use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn coefficient<T: Trace>(trace: &mut T, _: Operand<'_>) -> Result<T::Value> {
        use Primitive::*;
        use Source::*;
        trace.bind(Cos, &[&trace.read(Input(0))?])
    }
}
