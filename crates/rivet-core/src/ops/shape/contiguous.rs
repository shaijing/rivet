use crate::ops::definitions::*;
use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Direct, JetRule::Linear);
}

impl FragmentRule for Rule {
    fn fragment(_: FragmentContext<'_>) -> Result<Fragment<usize>> {
        Ok(Fragment::Add)
    }
}
