primitive! {
    IndexedAdd, infer Specific, jvp Direct => fragment(jvp),
    batch IndexedAdd, jet Sum, partial Fold, effects Pure,
}

use crate::{
    Result,
    ir::linear::fragment::{Fragment, FragmentContext},
};

fn jvp(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
    let crate::ir::Primitive::IndexedAdd(index) = ctx.op else {
        unreachable!("registered primitive family")
    };
    Ok(Fragment::IndexedAdd {
        index: ctx.active[1].then(|| index.clone()),
        select: index.select(),
    })
}
