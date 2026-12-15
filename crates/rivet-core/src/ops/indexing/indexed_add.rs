use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::IndexedAdd,
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Direct,
        batching: BatchingRule::IndexedAdd,
        jet: JetRule::Sum,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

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
