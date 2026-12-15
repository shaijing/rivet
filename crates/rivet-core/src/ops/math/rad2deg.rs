use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Rad2Deg,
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
        trace.bind(Scalar(180. / std::f64::consts::PI, input.dtype), &[])
    }
}
