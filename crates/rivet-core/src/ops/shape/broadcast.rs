pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Broadcast,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Direct,
    jvp: JvpRule::Direct(jvp),
    batching: BatchingRule::Broadcast,
    jet: JetRule::Linear,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    Ok(Fragment::Broadcast(ctx.input.shape.clone()))
}
