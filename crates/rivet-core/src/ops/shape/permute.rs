use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Permute,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Direct,
        batching: BatchingRule::Permute,
        jet: JetRule::Linear,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        let crate::ir::Primitive::Permute(axes) = ctx.op else {
            unreachable!("registered primitive family")
        };
        Ok(Fragment::Permute(axes.clone()))
    }
}
