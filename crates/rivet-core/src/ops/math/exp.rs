use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);

    fn coefficient<T: Trace>(trace: &mut T, _: Operand<'_>) -> Result<T::Value> {
        use Source::*;
        trace.read(Output)
    }
}
