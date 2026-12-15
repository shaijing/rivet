primitive! {
    Broadcast, infer Specific, jvp Direct => fragment(jvp),
    batch Broadcast, jet Linear, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    Ok(Fragment::Broadcast(ctx.input.shape.clone()))
}
