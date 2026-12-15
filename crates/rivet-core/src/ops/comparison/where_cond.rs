use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::WhereCond,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Diagonal,
        batching: BatchingRule::Select,
        jet: JetRule::Chain,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn partial(_: &Primitive, position: usize) -> Partial {
        if position == 0 {
            Partial::Zero
        } else {
            Partial::Scale
        }
    }

    fn coefficient<T: Trace>(
        trace: &mut T,
        Operand {
            position, input, ..
        }: Operand<'_>,
    ) -> Result<T::Value> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
        let mask = trace.read(Input(0))?;
        let zero = trace.bind(scalar(0.), &[])?;
        trace.bind(if position == 1 { Ne } else { Eq }, &[&mask, &zero])
    }
}
