use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::linear_map(BatchingRule::Broadcast);
}

impl FragmentRule for Rule {
    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        Ok(Fragment::Broadcast(ctx.input.shape.clone()))
    }
}
