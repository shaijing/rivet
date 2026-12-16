use crate::ir::linear::Bilinear;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef =
        PrimitiveDef::binary(JvpRule::Bilinear(Bilinear::Mul), JetRule::Product);
}
