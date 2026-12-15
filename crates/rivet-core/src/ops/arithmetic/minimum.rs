use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Minimum,
        abstract_eval: AbstractEvalRule::Binary,
        jvp: JvpRule::Diagonal,
        batching: BatchingRule::Binary,
        jet: JetRule::Chain,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        crate::ir::linear::nonlinear::extrema_slope(trace, operand)
    }
}
