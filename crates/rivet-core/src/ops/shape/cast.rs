primitive! {
    Cast, infer Specific, jvp Direct => fragment(jvp),
    batch Unary, jet Linear, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    let crate::ir::Primitive::Cast(dtype) = ctx.op else {
        unreachable!("registered primitive family")
    };
    Ok(Fragment::Cast(ctx.input.dtype, *dtype))
}
