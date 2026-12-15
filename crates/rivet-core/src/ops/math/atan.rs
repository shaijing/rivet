use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Atan,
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
        let x = trace.read(Source::Input(0))?;
        let one = trace.bind(Scalar(1., input.dtype), &[])?;
        let r = trace.bind(Hypot, &[&one, &x])?;
        let inv = trace.bind(Div, &[&one, &r])?;
        trace.bind(Div, &[&inv, &r])
    }
}
