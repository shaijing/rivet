use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn partial(op: &Primitive, _: usize) -> Partial<'_> {
        match op {
            Primitive::Powf(0.) => Partial::Zero,
            Primitive::Powf(1.) => Partial::Identity,
            _ => Partial::Scale,
        }
    }

    fn coefficient<T: Trace>(
        trace: &mut T,
        Operand { op, input, .. }: Operand<'_>,
    ) -> Result<T::Value> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
        let Powf(p) = op else {
            unreachable!("registered primitive family")
        };
        if matches!(p, 0. | 1.) {
            return trace.bind(scalar(*p), &[]);
        }
        let scale = trace.bind(scalar(*p), &[])?;
        let power = trace.bind(Powf(*p - 1.), &[&trace.read(Input(0))?])?;
        trace.bind(Mul, &[&scale, &power])
    }
}
