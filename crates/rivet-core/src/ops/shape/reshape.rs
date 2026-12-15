use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Reshape,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Direct,
        batching: BatchingRule::Reshape,
        jet: JetRule::Linear,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        Ok(Fragment::Reshape(ctx.input.shape.clone()))
    }
}
