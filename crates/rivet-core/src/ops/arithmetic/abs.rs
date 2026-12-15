use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{Primitive, TensorSpec, linear::nonlinear::Source},
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Abs,
    abstract_eval: AbstractEvalRule::Preserve,
    linearize: LinearizeRule::Diagonal,
    jvp: JvpRule::Emit(|ctx| ctx.diagonal()),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

pub(crate) fn coefficient<V>(
    _op: &Primitive,
    _position: usize,
    input: &TensorSpec,
    mut read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::*;
    use Source::*;
    let scalar = |n| Scalar(n, input.dtype);
    let x = read(Input(0))?;
    let zero = bind(scalar(0.), &[])?;
    let pos = bind(Less, &[&zero, &x])?;
    let neg = bind(Less, &[&x, &zero])?;
    let sign = bind(Sub, &[&pos, &neg])?;
    // Preserve a NaN slope without turning +/-infinity into NaN.
    let ordered = bind(Eq, &[&x, &x])?;
    bind(Div, &[&sign, &ordered])
}
