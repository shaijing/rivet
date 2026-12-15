use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{
        Primitive,
        linear::nonlinear::{Diagonal, SlopeContext, Source},
    },
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Abs,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::diagonal::<AbsSlope>(),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct AbsSlope;

impl Diagonal for AbsSlope {
    fn coefficient<V>(
        SlopeContext {
            input, read, bind, ..
        }: SlopeContext<'_, V>,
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
}
