pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::LoopGuard,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Guard,
    jvp: JvpRule::Emit(|ctx| ctx.guard()),
    batching: BatchingRule::Guard,
    jet: JetRule::Guard,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Guard,
};
