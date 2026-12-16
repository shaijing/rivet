use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Direct,
        batching: BatchingRule::IndexedAdd,
        jet: JetRule::Sum,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };
}

impl FragmentRule for Rule {
    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        let crate::ir::Primitive::IndexedAdd(index) = ctx.op else {
            unreachable!("registered primitive family")
        };
        Ok(Fragment::IndexedAdd {
            index: ctx.active[1].then(|| index.clone()),
            select: index.select(),
        })
    }
}

impl BatchRule for Rule {
    fn batch(ctx: BatchContext<'_>) -> crate::Result<crate::ir::Expr> {
        use crate::ir::Primitive::IndexedAdd;
        let IndexedAdd(action) = ctx.op() else {
            unreachable!("registered primitive family")
        };
        let base = ctx.lanes(0)?;
        let source = ctx.lanes(1)?;
        base.bind(IndexedAdd(action.batched(ctx.size)?), &[&base, &source])
    }
}
