pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::IndexedAdd,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Direct,
    jvp: JvpRule::Direct(jvp),
    batching: BatchingRule::IndexedAdd,
    jet: JetRule::Sum,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    let crate::ir::Primitive::IndexedAdd(index) = ctx.op else {
        unreachable!("registered primitive family")
    };
    Ok(Fragment::IndexedAdd {
        index: ctx.active[1].then(|| index.clone()),
        select: index.select(),
    })
}
