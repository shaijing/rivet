use crate::ir::linear::{JvpContext, JvpResult};

primitive! {
    Matmul, infer Matrix, jvp Matrix => emit(jvp),
    batch Matrix, jet Product, partial Fold, effects Pure,
}

fn jvp(mut ctx: JvpContext<'_>) -> JvpResult {
    let [(x, dx), (y, dy)] = ctx.binary_inputs();
    let lhs = ctx.matmul_tangent(dx, y, false)?;
    let rhs = ctx.matmul_tangent(dy, x, true)?;
    ctx.add_tangents(lhs, rhs)
}
