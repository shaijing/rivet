use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Abs,
        abstract_eval: AbstractEvalRule::Preserve,
        jvp: JvpRule::Diagonal,
        batching: BatchingRule::Unary,
        jet: JetRule::Chain,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn coefficient<T: Trace>(
        trace: &mut T,
        Operand { input, .. }: Operand<'_>,
    ) -> Result<T::Value> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
        let x = trace.read(Input(0))?;
        let zero = trace.bind(scalar(0.), &[])?;
        let pos = trace.bind(Less, &[&zero, &x])?;
        let neg = trace.bind(Less, &[&x, &zero])?;
        let sign = trace.bind(Sub, &[&pos, &neg])?;
        // Preserve a NaN slope without turning +/-infinity into NaN.
        let ordered = trace.bind(Eq, &[&x, &x])?;
        trace.bind(Div, &[&sign, &ordered])
    }
}
