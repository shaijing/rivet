use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn coefficient<T: Trace>(
        trace: &mut T,
        Operand { input, .. }: Operand<'_>,
    ) -> Result<T::Value> {
        use Primitive::*;
        let x = trace.read(Source::Input(0))?;
        let one = trace.bind(Scalar(1., input.dtype), &[])?;
        let a = trace.bind(Sub, &[&one, &x])?;
        let b = trace.bind(Add, &[&one, &x])?;
        let a = trace.bind(Sqrt, &[&a])?;
        let b = trace.bind(Sqrt, &[&b])?;
        let one = trace.bind(Neg, &[&one])?;
        let d = trace.bind(Div, &[&one, &a])?;
        trace.bind(Div, &[&d, &b])
    }
}
