primitive! {
    Neg, infer Preserve, jvp Direct => fragment(jvp),
    batch Unary, jet Linear, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

fn jvp(_: FragmentContext<'_>) -> Result<Fragment<usize>> {
    Ok(Fragment::Neg)
}
