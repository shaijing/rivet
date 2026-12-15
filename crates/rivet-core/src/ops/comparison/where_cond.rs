use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{Primitive, TensorSpec, linear::nonlinear::Source},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::WhereCond,
    abstract_eval: AbstractEvalRule::Specific,
    linearize: LinearizeRule::Diagonal,
    jvp: JvpRule::Emit(|ctx| ctx.diagonal()),
    batching: BatchingRule::Select,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

pub(crate) fn coefficient<V>(
    _op: &Primitive,
    position: usize,
    input: &TensorSpec,
    mut read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::*;
    use Source::*;
    let scalar = |n| Scalar(n, input.dtype);
    let mask = read(Input(0))?;
    let zero = bind(scalar(0.), &[])?;
    bind(if position == 1 { Ne } else { Eq }, &[&mask, &zero])
}
