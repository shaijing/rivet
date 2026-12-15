pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Less,
    abstract_eval: AbstractEvalRule::Binary,
    linearize: LinearizeRule::Zero,
    jvp: JvpRule::Emit(|_| Ok(None)),
    batching: BatchingRule::Binary,
    jet: JetRule::Zero,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};
