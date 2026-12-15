pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Constant,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Zero,
    jvp: JvpRule::Emit(|_| Ok(None)),
    batching: BatchingRule::Shared,
    jet: JetRule::Zero,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
