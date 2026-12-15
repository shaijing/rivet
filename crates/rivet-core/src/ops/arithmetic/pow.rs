use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{
        Primitive,
        linear::nonlinear::{Diagonal, SlopeContext, Source},
    },
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Pow,
    abstract_eval: AbstractEvalRule::Binary,
    jvp: JvpRule::diagonal::<PowSlope>(),
    batching: BatchingRule::Binary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct PowSlope;

impl Diagonal for PowSlope {
    fn coefficient<V>(
        SlopeContext {
            position,
            input,
            read,
            bind,
            ..
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
        let x = read(Input(0))?;
        let y = read(Input(1))?;
        let zero = bind(scalar(0.), &[])?;
        let one = bind(scalar(1.), &[])?;
        // Less is a stopped, elementwise 0/1 predicate. Testing both
        // signs handles signed zeros without rounding tiny bases away.
        // NaN inputs still propagate through the arithmetic below.
        let mut is_zero = |v: &V| {
            let neg = bind(Less, &[v, &zero])?;
            let pos = bind(Less, &[&zero, v])?;
            let nonzero = bind(Add, &[&neg, &pos])?;
            bind(Sub, &[&one, &nonzero])
        };
        let base_zero = is_zero(&x)?;
        if position == 0 {
            // x^0 is constant, including at zero. Keep the original
            // exponent elsewhere for higher derivatives.
            let exponent_zero = is_zero(&y)?;
            let shift = bind(Mul, &[&base_zero, &exponent_zero])?;
            let previous = bind(Sub, &[&y, &one])?;
            let safe = bind(Add, &[&previous, &shift])?;
            let power = bind(Pow, &[&x, &safe])?;
            bind(Mul, &[&y, &power])
        } else {
            // 0^y is constant for y>0. Mask before log, since
            // multiplying an evaluated log(0) by zero yields NaN.
            let positive = bind(Less, &[&zero, &y])?;
            let shift = bind(Mul, &[&base_zero, &positive])?;
            let safe = bind(Add, &[&x, &shift])?;
            let log = bind(Log, &[&safe])?;
            bind(Mul, &[&read(Output)?, &log])
        }
    }
}
