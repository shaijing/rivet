use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Sub,
    abstract_eval: AbstractEvalRule::Binary,
    jvp: JvpRule::Direct(jvp),
    batching: BatchingRule::Binary,
    jet: JetRule::Sum,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

fn jvp(_: FragmentContext<'_>) -> Result<Fragment<usize>> {
    Ok(Fragment::Sub)
}
