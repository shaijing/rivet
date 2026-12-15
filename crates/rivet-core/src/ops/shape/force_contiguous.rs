use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        family: RuleFamily::ForceContiguous,
        abstract_eval: AbstractEvalRule::Preserve,
        jvp: JvpRule::Direct,
        batching: BatchingRule::Unary,
        jet: JetRule::Linear,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };

    fn fragment(_: FragmentContext<'_>) -> Result<Fragment<usize>> {
        Ok(Fragment::Add)
    }
}
