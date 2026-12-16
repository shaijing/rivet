use crate::ops::definitions::*;
use crate::{
    Result,
    ir::{Expr, batch::Value},
};

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef {
        abstract_eval: AbstractEvalRule::Matrix,
        jvp: JvpRule::Bilinear,
        batching: BatchingRule::Matrix,
        jet: JetRule::Product,
        partial_eval: PartialEvalRule::Fold,
        effects: EffectRule::Pure,
    };
}

impl BilinearRule for Rule {
    fn product_term(term: ProductTerm<'_>, position: usize) -> crate::Result<TangentId> {
        // dA @ B for the left input, A @ dB for the right.
        term.contract(position == 1)
    }
}

fn matrix(value: &Value, rank: usize, left: bool) -> Result<Expr> {
    let [k] = value.lane() else {
        return value.align(rank);
    };
    // Promote a lane vector before broadcasting the matrix prefixes.
    // Otherwise the new batch dimension becomes a contraction axis.
    let mut dims = if value.mapped {
        let mut dims = vec![1; rank + 1];
        dims[0] = value.expr.spec().shape.dims()[0];
        dims
    } else {
        vec![1; 2]
    };
    let axis = dims.len() - if left { 1 } else { 2 };
    dims[axis] = *k;
    value.expr.reshape(dims)
}

impl BatchRule for Rule {
    fn batch(ctx: BatchContext<'_>) -> crate::Result<crate::ir::Expr> {
        let lhs = ctx.input(0);
        let rhs = ctx.input(1);
        let l = lhs.lane().len();
        let r = rhs.lane().len();
        // A batch of row vectors times a shared matrix is a single GEMM.
        if lhs.mapped && l == 1 && !rhs.mapped && r <= 2 {
            return lhs.expr.matmul(&rhs.expr);
        }
        let rank = l.max(r).max(2);
        let value = matrix(lhs, rank, true)?.matmul(&matrix(rhs, rank, false)?)?;
        if l == 1 || r == 1 {
            value.reshape(ctx.shape())
        } else {
            Ok(value)
        }
    }
}
