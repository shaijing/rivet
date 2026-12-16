use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::binary(JvpRule::Direct, JetRule::Sum);
}

impl FragmentRule for Rule {
    fn fragment(_: FragmentContext<'_>) -> Result<Fragment<usize>> {
        Ok(Fragment::Sub)
    }
}
