use crate::tensor::ops::linalg::mutation::linear as linear_update;
use crate::tensor::ops::{RankOptions, RankUpdate, special::Mutation};
use crate::{ExclusiveTensor, OpParams, Result, Tensor};

macro_rules! write {
    ($op:ident, $other_ty:ty, |$dst:ident,$other:pat_param,$params:pat_param,$id:ident| $body:expr) => {
        impl Mutation for crate::primitives::$op {
            const ID: crate::OpId = crate::OpId::$op;
            type Other<'a> = $other_ty;
            fn apply<'a>(
                $dst: &'a mut ExclusiveTensor,
                $other: Self::Other<'a>,
                params: &OpParams,
            ) -> Result<()> {
                let $id = Self::ID;
                let $params = params else {
                    return Err(crate::Error::InvalidArgument {
                        op: $id.name(),
                        reason: "incompatible mutation parameters",
                    });
                };
                $body
            }
        }
    };
}
write!(
    BaddbmmInPlace,
    [&'a Tensor; 2],
    |dst, [a, b], OpParams::Coefficients { alpha, beta }, id| linear_update!(
        dst.dtype(),
        id.name(),
        update_batch,
        dst,
        a,
        b,
        *alpha,
        *beta,
        false
    )
);
write!(
    AddbmmInPlace,
    [&'a Tensor; 2],
    |dst, [a, b], OpParams::Coefficients { alpha, beta }, id| linear_update!(
        dst.dtype(),
        id.name(),
        update_batch,
        dst,
        a,
        b,
        *alpha,
        *beta,
        true
    )
);
write!(
    GramInPlace,
    [&'a Tensor; 1],
    |dst, [a], OpParams::Transpose(transpose), id| linear_update!(
        dst.dtype(),
        id.name(),
        update_gram,
        dst,
        a,
        *transpose
    )
);
write!(
    GramUpdateInPlace,
    [&'a Tensor; 1],
    |dst,
     [a],
     OpParams::GramUpdate {
         transpose,
         alpha,
         beta,
         upper,
     },
     id| linear_update!(
        dst.dtype(),
        id.name(),
        update_rank,
        dst,
        a,
        None,
        RankOptions {
            kind: RankUpdate::Gram,
            transpose: *transpose,
            upper: *upper,
            alpha: *alpha,
            beta: *beta
        }
    )
);
write!(
    SymmetricRank1UpdateInPlace,
    [&'a Tensor; 1],
    |dst, [x], OpParams::RankUpdate { alpha, beta, upper }, id| linear_update!(
        dst.dtype(),
        id.name(),
        update_rank,
        dst,
        x,
        None,
        RankOptions {
            kind: RankUpdate::One,
            transpose: false,
            upper: *upper,
            alpha: *alpha,
            beta: *beta
        }
    )
);
write!(
    SymmetricRank2UpdateInPlace,
    [&'a Tensor; 2],
    |dst, [x, y], OpParams::RankUpdate { alpha, beta, upper }, id| linear_update!(
        dst.dtype(),
        id.name(),
        update_rank,
        dst,
        x,
        Some(y),
        RankOptions {
            kind: RankUpdate::Two,
            transpose: false,
            upper: *upper,
            alpha: *alpha,
            beta: *beta
        }
    )
);
write!(
    SymmetricRank2kUpdateInPlace,
    [&'a Tensor; 2],
    |dst,
     [a, b],
     OpParams::GramUpdate {
         transpose,
         alpha,
         beta,
         upper,
     },
     id| linear_update!(
        dst.dtype(),
        id.name(),
        update_rank,
        dst,
        a,
        Some(b),
        RankOptions {
            kind: RankUpdate::TwoK,
            transpose: *transpose,
            upper: *upper,
            alpha: *alpha,
            beta: *beta
        }
    )
);
write!(
    AddmmInPlace,
    [&'a Tensor; 2],
    |dst, [a, b], OpParams::Coefficients { alpha, beta }, id| linear_update!(
        dst.dtype(),
        id.name(),
        update_mm,
        dst,
        a,
        b,
        *alpha,
        *beta
    )
);
write!(
    AddmvInPlace,
    [&'a Tensor; 2],
    |dst, [a, x], OpParams::Coefficients { alpha, beta }, id| linear_update!(
        dst.dtype(),
        id.name(),
        update_mv,
        dst,
        a,
        x,
        *alpha,
        *beta
    )
);
write!(
    AddrInPlace,
    [&'a Tensor; 2],
    |dst, [x, y], OpParams::Coefficients { alpha, beta }, id| linear_update!(
        dst.dtype(),
        id.name(),
        update_outer,
        dst,
        x,
        y,
        *alpha,
        *beta
    )
);
write!(
    BatchAddmvInPlace,
    [&'a Tensor; 2],
    |dst,
     [a, x],
     OpParams::BatchAddmv {
         alpha,
         beta,
         transpose,
     },
     id| linear_update!(
        dst.dtype(),
        id.name(),
        mv_into,
        dst,
        a,
        x,
        *alpha,
        *beta,
        *transpose
    )
);
write!(
    BatchTriangularSolveInPlace,
    [&'a Tensor; 1],
    |dst, [a], OpParams::Triangular { options }, id| linear_update!(
        dst.dtype(),
        id.name(),
        solve_owned,
        dst,
        a,
        *options,
        false
    )
);
write!(
    BatchTriangularSolveVectorInPlace,
    [&'a Tensor; 1],
    |dst, [a], OpParams::Triangular { options }, id| linear_update!(
        dst.dtype(),
        id.name(),
        solve_owned,
        dst,
        a,
        *options,
        true
    )
);
write!(
    Axpy,
    [&'a Tensor; 1],
    |x, [y], OpParams::Alpha(a), id| linear_update!(x.dtype(), id.name(), update_axpy, x, *a, y)
);
write!(
    Scale,
    [&'a Tensor; 0],
    |x, [], OpParams::Alpha(a), id| linear_update!(x.dtype(), id.name(), update_scale, x, *a)
);
write!(Axpby, [&'a Tensor; 1], |x,
                                [y],
                                OpParams::Coefficients {
                                    alpha,
                                    beta,
                                },
                                id| linear_update!(
    x.dtype(),
    id.name(),
    update_axpby,
    x,
    *alpha,
    y,
    *beta
));
write!(CopyFrom, [&'a Tensor; 1], |x, [y], OpParams::None, id| {
    if x.device().is_host() {
        // Inference already checked the shape, device and dtype. A Host
        // destination may be a non-overlapping view with arbitrary strides.
        let (storage, dest) = x.storage_and_layout_mut();
        let source = y.layout()?;
        numeric_type!(y.dtype(), |T| {
            let src = y.storage()?.as_slice::<T>()?;
            let dst = storage.as_mut_slice::<T>()?;
            if let (Some((a, b)), Some((c, d))) =
                (dest.contiguous_offsets(), source.contiguous_offsets())
            {
                dst[a..b].copy_from_slice(&src[c..d]);
            } else {
                for (to, from) in dest.strided_index().zip(source.strided_index()) {
                    dst[to] = src[from];
                }
            }
            Ok(())
        })
    } else {
        linear_update!(x.dtype(), id.name(), update_copy, x, y)
    }
});
write!(
    Rotate,
    &'a mut ExclusiveTensor,
    |x, y, OpParams::Rotation { c, s }, id| linear_update!(
        x.dtype(),
        id.name(),
        update_rotate,
        x,
        y,
        *c,
        *s
    )
);
write!(
    Swap,
    &'a mut ExclusiveTensor,
    |x, y, OpParams::None, id| linear_update!(x.dtype(), id.name(), update_swap, x, y)
);
