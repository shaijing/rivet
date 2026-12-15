use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Pow,
        abstract_eval: AbstractEvalRule::Binary,
        jvp: JvpRule::Diagonal,
        batching: BatchingRule::Binary,
        jet: JetRule::Chain,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn coefficient<T: Trace>(
        trace: &mut T,
        Operand {
            position, input, ..
        }: Operand<'_>,
    ) -> Result<T::Value> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
        let x = trace.read(Input(0))?;
        let y = trace.read(Input(1))?;
        let zero = trace.bind(scalar(0.), &[])?;
        let one = trace.bind(scalar(1.), &[])?;
        // Less is a stopped, elementwise 0/1 predicate. Testing both
        // signs handles signed zeros without rounding tiny bases away.
        // NaN inputs still propagate through the arithmetic below.
        let mut is_zero = |v: &T::Value| {
            let neg = trace.bind(Less, &[v, &zero])?;
            let pos = trace.bind(Less, &[&zero, v])?;
            let nonzero = trace.bind(Add, &[&neg, &pos])?;
            trace.bind(Sub, &[&one, &nonzero])
        };
        let base_zero = is_zero(&x)?;
        if position == 0 {
            // x^0 is constant, including at zero. Keep the original
            // exponent elsewhere for higher derivatives.
            let exponent_zero = is_zero(&y)?;
            let shift = trace.bind(Mul, &[&base_zero, &exponent_zero])?;
            let previous = trace.bind(Sub, &[&y, &one])?;
            let safe = trace.bind(Add, &[&previous, &shift])?;
            let power = trace.bind(Pow, &[&x, &safe])?;
            trace.bind(Mul, &[&y, &power])
        } else {
            // 0^y is constant for y>0. Mask before log, since
            // multiplying an evaluated log(0) by zero yields NaN.
            let positive = trace.bind(Less, &[&zero, &y])?;
            let shift = trace.bind(Mul, &[&base_zero, &positive])?;
            let safe = trace.bind(Add, &[&x, &shift])?;
            let log = trace.bind(Log, &[&safe])?;
            trace.bind(Mul, &[&trace.read(Output)?, &log])
        }
    }
}
