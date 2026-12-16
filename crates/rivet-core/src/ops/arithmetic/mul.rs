use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::binary(JvpRule::Bilinear, JetRule::Product);
}

impl BilinearRule for Rule {
    fn product_term(term: ProductTerm<'_>, _: usize) -> crate::Result<TangentId> {
        term.scale()
    }
}
