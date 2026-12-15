primitive! {
    Sum, infer Specific, jvp Direct => fragment(jvp),
    batch Reduce, jet Linear, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    let crate::ir::Primitive::Sum(axes, keep) = ctx.op else {
        unreachable!("registered primitive family")
    };
    Ok(Fragment::sum(&ctx.input.shape, axes, *keep))
}
