use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::linear_map(BatchingRule::Permute);
}

impl FragmentRule for Rule {
    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        let crate::ir::Primitive::Permute(axes) = ctx.op else {
            unreachable!("registered primitive family")
        };
        Ok(Fragment::Permute(axes.clone()))
    }
}

impl BatchRule for Rule {
    fn batch(ctx: BatchContext<'_>) -> crate::Result<crate::ir::Expr> {
        let crate::ir::Primitive::Permute(axes) = ctx.op() else {
            unreachable!("registered primitive family")
        };
        let order = std::iter::once(0)
            .chain(axes.iter().map(|&a| a + 1))
            .collect::<Vec<_>>();
        ctx.input(0).expr.permute(&order)
    }
}
