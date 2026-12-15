use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{Primitive, TensorSpec, linear::nonlinear::Source},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Mean,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Diagonal,
    jvp: JvpRule::Emit(|ctx| ctx.diagonal()),
    batching: BatchingRule::Reduce,
    jet: JetRule::Linear,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

pub(crate) fn coefficient<V>(
    op: &Primitive,
    _position: usize,
    input: &TensorSpec,
    _read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::*;
    let scalar = |n| Scalar(n, input.dtype);
    let Mean(axes, _) = op else {
        unreachable!("registered primitive family")
    };
    let count = axes.iter().try_fold(1usize, |n, &axis| {
        n.checked_mul(input.shape.dims()[axis])
            .ok_or(crate::Error::ShapeElementCountOverflow)
    })?;
    bind(scalar(1. / count as f64), &[])
}
