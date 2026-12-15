use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::Sub,
        abstract_eval: AbstractEvalRule::Binary,
        jvp: JvpRule::Direct,
        batching: BatchingRule::Binary,
        jet: JetRule::Sum,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn fragment(_: FragmentContext<'_>) -> Result<Fragment<usize>> {
        Ok(Fragment::Sub)
    }
}
