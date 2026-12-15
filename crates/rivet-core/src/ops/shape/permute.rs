primitive! {
    Permute, infer Specific, jvp Direct => fragment(jvp),
    batch Permute, jet Linear, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    let crate::ir::Primitive::Permute(axes) = ctx.op else {
        unreachable!("registered primitive family")
    };
    Ok(Fragment::Permute(axes.clone()))
}
