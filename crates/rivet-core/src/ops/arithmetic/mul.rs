use crate::ir::linear::{JvpContext, JvpResult};

primitive! {
    Mul, infer Binary, jvp Direct => emit(jvp),
    batch Binary, jet Product, partial Fold, effects Pure,
}

fn jvp(mut ctx: JvpContext<'_>) -> JvpResult {
    let [(x, dx), (y, dy)] = ctx.binary_inputs();
    let lhs = ctx.mul_tangent(dx, y)?;
    let rhs = ctx.mul_tangent(dy, x)?;
    ctx.add_tangents(lhs, rhs)
}
