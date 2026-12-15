pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Loop,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Loop,
    jvp: JvpRule::Emit(|ctx| ctx.loop_region()),
    batching: BatchingRule::Loop,
    jet: JetRule::Unsupported,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Loop,
};
