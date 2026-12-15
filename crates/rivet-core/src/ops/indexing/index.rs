primitive! {
    Index, infer Specific, jvp Direct => fragment(jvp),
    batch Index, jet Linear, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    let crate::ir::Primitive::Index(index) = ctx.op else {
        unreachable!("registered primitive family")
    };
    Ok(Fragment::Index(index.clone()))
}
