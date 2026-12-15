use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Cos,
        abstract_eval: AbstractEvalRule::Preserve,
        jvp: JvpRule::Diagonal,
        batching: BatchingRule::Unary,
        jet: JetRule::Chain,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn coefficient<T: Trace>(trace: &mut T, _: Operand<'_>) -> Result<T::Value> {
        use Primitive::*;
        use Source::*;
        let sin = trace.bind(Sin, &[&trace.read(Input(0))?])?;
        trace.bind(Neg, &[&sin])
    }
}
