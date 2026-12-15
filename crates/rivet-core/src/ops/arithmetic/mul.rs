pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
use crate::ir::linear::{JvpContext, JvpResult};
use crate::ops::definitions::*;

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Mul,
    abstract_eval: AbstractEvalRule::Binary,
    linearize: LinearizeRule::Direct,
    jvp: JvpRule::Emit(jvp),
    batching: BatchingRule::Binary,
    jet: JetRule::Product,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

fn jvp(mut ctx: JvpContext<'_>) -> JvpResult {
    let [(x, dx), (y, dy)] = ctx.binary_inputs();
    let lhs = ctx.mul_tangent(dx, y)?;
    let rhs = ctx.mul_tangent(dy, x)?;
    ctx.add_tangents(lhs, rhs)
}
