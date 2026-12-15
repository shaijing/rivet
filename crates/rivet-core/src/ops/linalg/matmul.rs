pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ir::linear::{JvpContext, JvpResult};
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Matmul,
    abstract_eval: AbstractEvalRule::Matrix,
    linearize: LinearizeRule::Matrix,
    jvp: JvpRule::Emit(jvp),
    batching: BatchingRule::Matrix,
    jet: JetRule::Product,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

fn jvp(mut ctx: JvpContext<'_>) -> JvpResult {
    let [(x, dx), (y, dy)] = ctx.binary_inputs();
    let lhs = ctx.matmul_tangent(dx, y, false)?;
    let rhs = ctx.matmul_tangent(dy, x, true)?;
    ctx.add_tangents(lhs, rhs)
}
