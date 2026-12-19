//! Linear algebra registrations and shape adapters.
use super::adapter::broadcast_inputs;
use super::adapter::linear as linear_update;
use super::extensions;
use crate::tensor::ops::{RankOptions, RankUpdate};
use crate::{MatrixSide, OpParams, Result, Tensor, TriangularOptions};

macro_rules! linear {
    ($xs:ident, $id:ident, $fun:ident, $($arg:expr),+) => {
        super::adapter::linear!($xs[0].dtype(), $id.name(), $fun, $($arg),+)
    }
}

// Vector operands share the matrix kernel without binding the operation again.
fn column(rhs: &Tensor, apply: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    if rhs.rank() == 1 {
        apply(&rhs.unsqueeze(1)?)?.squeeze(1)
    } else {
        apply(rhs)
    }
}

host_kernels! { KERNELS;
    F32_F64 => [
        NormL1: TypedStructured(|xs, (), id| linear!(xs, id, norm_l1, xs[0])),
        Outer: TypedStructured(|xs, (), id|
            linear!(xs, id, outer, xs[0], xs[1], None, 1., 0.)),
        Addmm: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id|
            linear!(xs, id, addmm, xs[0], xs[1], xs[2], *alpha, *beta)),
        Addmv: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id|
            linear!(xs, id, addmv, xs[0], xs[1], xs[2], *alpha, *beta)),
        Addr: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id|
            linear!(xs, id, outer, xs[1], xs[2], Some(xs[0]), *alpha, *beta)),
        Gram: Structured(|xs, OpParams::Transpose(transpose), _shape, id|
            linear!(xs, id, gram, xs[0], *transpose)),
        SymmetricMatmul: Structured(|xs, OpParams::Upper { upper }, _shape, id|
            linear!(xs, id, symmetric, xs[0], xs[1], *upper)),
        SymmetricMv: Structured(|xs, OpParams::Upper { upper }, _shape, id|
            column(xs[1], |rhs| linear!(xs, id, symmetric, xs[0], rhs, *upper))),
        TriangularSolve: Structured(|xs, OpParams::Triangle { upper, unit_diagonal }, _shape, id|
            column(xs[1], |rhs| linear!(xs, id, triangular, xs[0], rhs, *upper, *unit_diagonal))),
        BaddbmmInPlace: Exclusive(|dst, [a, b], OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype(), id.name(), update_batch, dst, a, b, *alpha, *beta, false)),
        AddbmmInPlace: Exclusive(|dst, [a, b], OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype(), id.name(), update_batch, dst, a, b, *alpha, *beta, true)),
        GramInPlace: Exclusive(|dst, [a], OpParams::Transpose(transpose), id|
            linear_update!(dst.dtype(), id.name(), update_gram, dst, a, *transpose)),
        GramUpdateInPlace: Exclusive(|dst, [a], OpParams::GramUpdate { transpose, alpha, beta, upper }, id|
            linear_update!(dst.dtype(), id.name(), update_rank, dst, a, None, RankOptions { kind: RankUpdate::Gram, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta })),
        SymmetricRank1UpdateInPlace: Exclusive(|dst, [x], OpParams::RankUpdate { alpha, beta, upper }, id|
            linear_update!(dst.dtype(), id.name(), update_rank, dst, x, None, RankOptions { kind: RankUpdate::One, transpose: false, upper: *upper, alpha: *alpha, beta: *beta })),
        SymmetricRank2UpdateInPlace: Exclusive(|dst, [x, y], OpParams::RankUpdate { alpha, beta, upper }, id|
            linear_update!(dst.dtype(), id.name(), update_rank, dst, x, Some(y), RankOptions { kind: RankUpdate::Two, transpose: false, upper: *upper, alpha: *alpha, beta: *beta })),
        SymmetricRank2kUpdateInPlace: Exclusive(|dst, [a, b], OpParams::GramUpdate { transpose, alpha, beta, upper }, id|
            linear_update!(dst.dtype(), id.name(), update_rank, dst, a, Some(b), RankOptions { kind: RankUpdate::TwoK, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta })),
        AddmmInPlace: Exclusive(|dst, [a, b], OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype(), id.name(), update_mm, dst, a, b, *alpha, *beta)),
        AddmvInPlace: Exclusive(|dst, [a, x], OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype(), id.name(), update_mv, dst, a, x, *alpha, *beta)),
        AddrInPlace: Exclusive(|dst, [x, y], OpParams::Coefficients { alpha, beta }, id|
            linear_update!(dst.dtype(), id.name(), update_outer, dst, x, y, *alpha, *beta)),
        BatchAddmvInPlace: Exclusive(|dst, [a, x], OpParams::BatchAddmv { alpha, beta, transpose }, id|
            linear_update!(dst.dtype(), id.name(), mv_into, dst, a, x, *alpha, *beta, *transpose)),
        BatchTriangularSolveInPlace: Exclusive(|dst, [a], OpParams::Triangular { options }, id|
            linear_update!(dst.dtype(), id.name(), solve_owned, dst, a, *options, false)),
        BatchTriangularSolveVectorInPlace: Exclusive(|dst, [a], OpParams::Triangular { options }, id|
            linear_update!(dst.dtype(), id.name(), solve_owned, dst, a, *options, true)),
        Axpy: Exclusive(|x, [y], OpParams::Alpha(a), id|
            linear_update!(x.dtype(), id.name(), update_axpy, x, *a, y)),
        Scale: Exclusive(|x, [], OpParams::Alpha(a), id|
            linear_update!(x.dtype(), id.name(), update_scale, x, *a)),
        SymmetricRank1Update: Structured(|xs, OpParams::RankUpdate { alpha, beta, upper }, _shape, id|
            linear!(xs, id, rank, xs[0], xs[1], None, RankOptions {
                kind: RankUpdate::One, transpose: false, upper: *upper, alpha: *alpha, beta: *beta,
            })),
        SymmetricRank2Update: Structured(|xs, OpParams::RankUpdate { alpha, beta, upper }, _shape, id|
            linear!(xs, id, rank, xs[0], xs[1], Some(xs[2]), RankOptions {
                kind: RankUpdate::Two, transpose: false, upper: *upper, alpha: *alpha, beta: *beta,
            })),
        GramUpdate: Structured(|xs, OpParams::GramUpdate { transpose, alpha, beta, upper }, _shape, id|
            linear!(xs, id, rank, xs[0], xs[1], None, RankOptions {
                kind: RankUpdate::Gram, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta,
            })),
        SymmetricRank2kUpdate: Structured(|xs, OpParams::GramUpdate { transpose, alpha, beta, upper }, _shape, id|
            linear!(xs, id, rank, xs[0], xs[1], Some(xs[2]), RankOptions {
                kind: RankUpdate::TwoK, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta,
            })),
        Baddbmm: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id| {
            let (a, b, shape) = broadcast_inputs(xs[1], xs[2], false)?;
            linear!(xs, id, batch, xs[0], &a, &b, shape, *alpha, *beta, false)
        }),
        Addbmm: Structured(|xs, OpParams::Coefficients { alpha, beta }, _shape, id| {
            let (a, b, shape) = broadcast_inputs(xs[1], xs[2], true)?;
            linear!(xs, id, batch, xs[0], &a, &b, shape, *alpha, *beta, true)
        }),
        SymmetricMatmulWithSide: Structured(|xs, OpParams::Symmetric { upper, side }, _shape, id|
            linear!(xs, id, structured, xs[0], xs[1], TriangularOptions {
                upper: *upper, side: *side, ..Default::default()
            }, false, true)),
        TriangularMatmul: Structured(|xs, OpParams::Triangle { upper, unit_diagonal }, _shape, id|
            column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, TriangularOptions {
                upper: *upper, unit_diagonal: *unit_diagonal, ..Default::default()
            }, false, false))),
        TriangularMatmulWithOptions: Structured(|xs, OpParams::Triangular { options }, _shape, id|
            linear!(xs, id, structured, xs[0], xs[1], *options, false, false)),
        TriangularMv: Structured(|xs, OpParams::Triangle { upper, unit_diagonal }, _shape, id|
            column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, TriangularOptions {
                upper: *upper, unit_diagonal: *unit_diagonal, ..Default::default()
            }, false, false))),
        TriangularSolveWithOptions: Structured(|xs, OpParams::Triangular { options }, _shape, id|
            if options.side == MatrixSide::Left {
            column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, *options, true, false))
        } else {
            linear!(xs, id, structured, xs[0], xs[1], *options, true, false)
        }),
        MatrixCopy: Structured(|xs, OpParams::MatrixCopy { transpose, alpha }, _shape, id|
            linear!(xs, id, matrix_copy, xs[0], *transpose, *alpha)),
        ArgMaxAbs: Structured(|xs, OpParams::None, _shape, id| linear!(xs, id, argmax_abs, xs[0])),
        Axpby: Exclusive(|x, [y], OpParams::Coefficients { alpha, beta }, id|
            linear_update!(x.dtype(), id.name(), update_axpby, x, *alpha, y, *beta)),
        CopyFrom: Exclusive(|x, [y], OpParams::None, id|
            linear_update!(x.dtype(), id.name(), update_copy, x, y)),
        Rotate: Exclusive(|x, y, OpParams::Rotation { c, s }, id|
            linear_update!(x.dtype(), id.name(), update_rotate, x, y, *c, *s)),
        Swap: Exclusive(|x, y, OpParams::None, id|
            linear_update!(x.dtype(), id.name(), update_swap, x, y)),
        BatchMv: Structured(|xs, OpParams::Transpose(transpose), _shape, id|
            linear!(xs, id, mv, xs[0], xs[1], None, *transpose, 1., 0.)),
        BatchAddmv: Structured(|xs, OpParams::BatchAddmv { alpha, beta, transpose }, _shape, id|
            linear!(xs, id, mv, xs[1], xs[2], Some(xs[0]), *transpose, *alpha, *beta)),
        BatchTriangularSolve: Structured(|xs, OpParams::Triangular { options }, _shape, id|
            linear!(xs, id, solve_result, xs[0], xs[1], *options, false)),
        BatchTriangularSolveVector: Structured(|xs, OpParams::Triangular { options }, _shape, id|
            linear!(xs, id, solve_result, xs[0], xs[1], *options, true)),
    ],
}

host_kernels!(@bind internal_kernel Givens (a, b) {
    extensions::givens(a,b)
});
