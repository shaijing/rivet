use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::reduction(JvpRule::Direct, JetRule::Linear);
}

impl FragmentRule for Rule {
    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        let crate::ir::Primitive::Sum(axes, keep) = ctx.op else {
            unreachable!("registered primitive family")
        };
        Ok(Fragment::sum(&ctx.input.shape, axes, *keep))
    }
}

batch_reduction!(Sum);
