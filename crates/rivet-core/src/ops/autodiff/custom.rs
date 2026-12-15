pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Custom,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Custom,
    jvp: JvpRule::Emit(|ctx| ctx.custom()),
    batching: BatchingRule::Custom,
    jet: JetRule::Custom,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Pure,
};
