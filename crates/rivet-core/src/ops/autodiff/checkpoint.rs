pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Checkpoint,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Checkpoint,
    jvp: JvpRule::Emit(|ctx| ctx.checkpoint()),
    batching: BatchingRule::Checkpoint,
    jet: JetRule::Inline,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Checkpoint,
};
