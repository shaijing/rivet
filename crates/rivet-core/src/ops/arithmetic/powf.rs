use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{
        Primitive,
        linear::nonlinear::{Diagonal, Partial, SlopeContext, Source},
    },
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Powf,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::diagonal::<PowfSlope>(),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct PowfSlope;

impl Diagonal for PowfSlope {
    fn partial(op: &Primitive, _: usize) -> Partial {
        match op {
            Primitive::Powf(0.) => Partial::Zero,
            Primitive::Powf(1.) => Partial::Identity,
            _ => Partial::Scale,
        }
    }

    fn coefficient<V>(
        SlopeContext {
            op,
            input,
            read,
            bind,
            ..
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
        let Powf(p) = op else {
            unreachable!("registered primitive family")
        };
        if matches!(p, 0. | 1.) {
            return bind(scalar(*p), &[]);
        }
        let scale = bind(scalar(*p), &[])?;
        let power = bind(Powf(*p - 1.), &[&read(Input(0))?])?;
        bind(Mul, &[&scale, &power])
    }
}
