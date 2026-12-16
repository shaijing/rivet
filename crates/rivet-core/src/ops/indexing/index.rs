use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::linear_map(BatchingRule::Index);
}

impl FragmentRule for Rule {
    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        let crate::ir::Primitive::Index(index) = ctx.op else {
            unreachable!("registered primitive family")
        };
        Ok(Fragment::Index(index.clone()))
    }
}

impl BatchRule for Rule {
    fn batch(ctx: BatchContext<'_>) -> crate::Result<crate::ir::Expr> {
        use crate::ir::Primitive::Index;
        let Index(action) = ctx.op() else {
            unreachable!("registered primitive family")
        };
        let x = &ctx.input(0).expr;
        x.bind(Index(action.batched(ctx.size)?), &[x])
    }
}
