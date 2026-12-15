use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{
        Primitive,
        linear::nonlinear::{Diagonal, SlopeContext},
    },
};

pub(crate) const DEF: PrimitiveDef = PrimitiveDef {
    family: RuleFamily::Special,
    abstract_eval: AbstractEvalRule::Preserve,
    jvp: JvpRule::diagonal::<SpecialSlope>(),
    batching: BatchingRule::Unary,
    jet: JetRule::Chain,
    partial_eval: PartialEvalRule::Fold,
    effects: EffectRule::Pure,
};

struct SpecialSlope;

impl Diagonal for SpecialSlope {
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
        let Special(function) = op else {
            unreachable!("registered primitive family")
        };
        crate::ir::linear::special::slope(*function, input.dtype, read, bind)
    }
}
