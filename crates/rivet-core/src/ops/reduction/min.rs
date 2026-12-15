use crate::Result;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Min,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Diagonal,
        batching: BatchingRule::Reduce,
        jet: JetRule::Chain,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        crate::ir::linear::nonlinear::reduction_slope(trace, operand)
    }
}
