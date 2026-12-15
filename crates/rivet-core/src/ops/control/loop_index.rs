pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::LoopIndex,
    abstract_eval: AbstractEvalRule::Preserve,
    linearize: LinearizeRule::Zero,
    jvp: JvpRule::Emit(|_| Ok(None)),
    batching: BatchingRule::Unary,
    jet: JetRule::Zero,
    partial_eval: PartialEvalRule::Runtime,
    effects: EffectRule::Guard,
};
