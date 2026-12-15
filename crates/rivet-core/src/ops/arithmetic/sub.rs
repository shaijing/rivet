primitive! {
    Sub, infer Binary, jvp Direct => fragment(jvp),
    batch Binary, jet Sum, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

fn jvp(_: FragmentContext<'_>) -> Result<Fragment<usize>> {
    Ok(Fragment::Sub)
}
