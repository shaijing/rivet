use crate::Result;
use crate::ir::Primitive;
use crate::ops::definitions::*;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        abstract_eval: AbstractEvalRule::Specific,
        jvp: JvpRule::Diagonal,
        batching: BatchingRule::Select,
        jet: JetRule::Chain,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };
}

impl DiagonalRule for Rule {
    fn jet_term(trace: &mut JetTrace<'_, '_>, _: &Primitive, order: usize) -> Result<Term> {
        use crate::ir::jet::dense;
        let yes = trace.term(1, order)?;
        let no = trace.term(2, order)?;
        if yes.is_none() && no.is_none() {
            return Ok(None);
        }
        let a = dense(yes, trace.primal(1))?;
        let b = dense(no, trace.primal(2))?;
        Ok(Some(trace.primal(0).where_cond(&a, &b)?))
    }

    fn partial(_: &Primitive, position: usize) -> Partial<'_> {
        if position == 0 {
            Partial::Zero
        } else {
            // A zero multiplier would leak NaN or infinity from an inactive lane.
            Partial::Mask
        }
    }

    fn coefficient<T: Trace>(
        trace: &mut T,
        Operand {
            position, input, ..
        }: Operand<'_>,
    ) -> Result<T::Value> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
        let mask = trace.read(Input(0))?;
        let zero = trace.bind(scalar(0.), &[])?;
        trace.bind(if position == 1 { Ne } else { Eq }, &[&mask, &zero])
    }
}

impl BatchRule for Rule {
    fn batch(ctx: BatchContext<'_>) -> crate::Result<crate::ir::Expr> {
        ctx.aligned(0)?
            .where_cond(&ctx.aligned(1)?, &ctx.aligned(2)?)
    }
}
