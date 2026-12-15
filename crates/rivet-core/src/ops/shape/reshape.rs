use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Reshape,
    abstract_eval: AbstractEvalRule::Specific,
    jvp: JvpRule::Direct(jvp),
    batching: BatchingRule::Reshape,
    jet: JetRule::Linear,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    Ok(Fragment::Reshape(ctx.input.shape.clone()))
}
