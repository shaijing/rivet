pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Branch,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Branch,
    jvp: JvpRule::Emit(|ctx| ctx.branch()),
    batching: BatchingRule::Branch,
    jet: JetRule::Branch,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Branch,
};
