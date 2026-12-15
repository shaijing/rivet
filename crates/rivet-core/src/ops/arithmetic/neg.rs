pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Neg,
    abstract_eval: AbstractEvalRule::Preserve,
    linearize: LinearizeRule::Direct,
    jvp: JvpRule::Direct(jvp),
    batching: BatchingRule::Unary,
    jet: JetRule::Linear,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

fn jvp(_: FragmentContext<'_>) -> Result<Fragment<usize>> {
    Ok(Fragment::Neg)
}
