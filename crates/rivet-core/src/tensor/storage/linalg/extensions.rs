use super::*;
use crate::Layout;
use crate::backend::native::kernels::linalg::extensions::{self as kernels, ExtendedFloat};
use crate::ops::attributes::RankOptions;

pub(in crate::tensor) fn rank<T: ExtendedFloat>(
    c: &Tensor,
    a: &Tensor,
    b: Option<&Tensor>,
    options: RankOptions,
) -> Result<Tensor> {
    finish(
        kernels::rank_update(
            input::<T>(c)?,
            input::<T>(a)?,
            b.map(|b| input::<T>(b)).transpose()?,
            options,
        )?,
        c.shape().clone(),
    )
}

pub(super) fn broadcast_matrix_inputs(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    if a.rank() < 2 || b.rank() < 2 {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.dims().to_vec(),
            rhs: b.dims().to_vec(),
        });
    }
    let ad = a.dims();
    let bd = b.dims();
    let batch = Shape::from(ad[..ad.len() - 2].to_vec())
        .broadcast_shape_binary_op(&Shape::from(bd[..bd.len() - 2].to_vec()))?;
    let mut ashape = batch.dims().to_vec();
    ashape.extend_from_slice(&ad[ad.len() - 2..]);
    let mut bshape = batch.dims().to_vec();
    bshape.extend_from_slice(&bd[bd.len() - 2..]);
    Ok((a.broadcast_as(ashape)?, b.broadcast_as(bshape)?))
}

pub(in crate::tensor) fn broadcast_inputs(
    a: &Tensor,
    b: &Tensor,
    reduce: bool,
) -> Result<(Tensor, Tensor, Shape)> {
    let (a, b) = broadcast_matrix_inputs(a, b)?;
    let rank = a.rank();
    let mut shape = if reduce {
        Vec::new()
    } else {
        a.dims()[..rank - 2].to_vec()
    };
    shape.extend_from_slice(&[a.dims()[rank - 2], b.dims()[rank - 1]]);
    Ok((a, b, shape.into()))
}

pub(in crate::tensor) fn batch<T: ExtendedFloat>(
    c: &Tensor,
    a: &Tensor,
    b: &Tensor,
    shape: Shape,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<Tensor> {
    finish(
        linalg::batched_fused(
            input::<T>(a)?,
            input::<T>(b)?,
            Some(input::<T>(c)?),
            alpha,
            beta,
            reduce,
        )?,
        shape,
    )
}

pub(in crate::tensor) fn structured<T: ExtendedFloat>(
    a: &Tensor,
    b: &Tensor,
    o: TriangularOptions,
    solve: bool,
    symmetric: bool,
) -> Result<Tensor> {
    finish(
        kernels::structured(input::<T>(a)?, input::<T>(b)?, o, solve, symmetric)?,
        b.shape().clone(),
    )
}

pub(in crate::tensor) fn matrix_copy<T: ExtendedFloat>(
    x: &Tensor,
    transpose: bool,
    alpha: f64,
) -> Result<Tensor> {
    let out = kernels::matrix_copy(input::<T>(x)?, transpose, alpha)?;
    let dims = x.dims();
    let shape = if transpose {
        (dims[1], dims[0])
    } else {
        (dims[0], dims[1])
    };
    finish(out, shape)
}

pub(in crate::tensor) fn argmax_abs<T: ExtendedFloat>(x: &Tensor) -> Result<usize> {
    kernels::argmax_abs(input::<T>(x)?)
}

fn matrix_dims(t: &ExclusiveTensor) -> Result<[usize; 2]> {
    let [m, n] = *t.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: t.layout.dims().len(),
        });
    };
    Ok([m, n])
}

pub(in crate::tensor) fn update_batch<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: &Tensor,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<()> {
    let op = if reduce { "addbmm" } else { "baddbmm" };
    let (a, b, shape) = broadcast_inputs(a, b, reduce)?;
    if t.layout.shape() != &shape {
        return Err(Error::ShapeMismatchBinary {
            lhs: t.layout.dims().to_vec(),
            rhs: shape.dims().to_vec(),
        });
    }
    let a = input::<T>(&a)?;
    let b = input::<T>(&b)?;
    linalg::batched_into(
        mutable_values::<T>(t, op)?,
        shape.dims(),
        a,
        b,
        alpha,
        beta,
        reduce,
    )
}

pub(in crate::tensor) fn update_gram<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    transpose: bool,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a)?;
    linalg::gram_into(mutable_values::<T>(t, "gram")?, &dims, a, transpose)
}

pub(in crate::tensor) fn update_rank<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: Option<&Tensor>,
    options: RankOptions,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a)?;
    let b = b.map(|b| input::<T>(b)).transpose()?;
    kernels::rank_update_into(mutable_values::<T>(t, "rank_update")?, &dims, a, b, options)
}

pub(in crate::tensor) fn update_mm<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a)?;
    let b = input::<T>(b)?;
    kernels::matmul_into(mutable_values::<T>(t, "addmm")?, &dims, a, b, alpha, beta)
}

pub(in crate::tensor) fn update_mv<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    x: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let [m] = *t.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: t.layout.dims().len(),
        });
    };
    let [k] = *x.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: x.rank(),
        });
    };
    let layout = Layout::new(
        (k, 1).into(),
        vec![x.stride()[0], 1],
        x.layout().start_offset(),
    )?;
    let x = Input::new(x.storage().as_slice::<T>()?, &layout)?;
    let a = input::<T>(a)?;
    kernels::matmul_into(mutable_values::<T>(t, "addmv")?, &[m, 1], a, x, alpha, beta)
}

pub(in crate::tensor) fn update_outer<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    x: &Tensor,
    y: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let x = input::<T>(x)?;
    let y = input::<T>(y)?;
    kernels::outer_into(mutable_values::<T>(t, "addr")?, &dims, x, y, alpha, beta)
}

pub(in crate::tensor) fn update_axpby<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    alpha: f64,
    x: &Tensor,
    beta: f64,
) -> Result<()> {
    let x = input::<T>(x)?;
    kernels::axpby(mutable_values::<T>(t, "axpby")?, x, alpha, beta);
    Ok(())
}

pub(in crate::tensor) fn update_copy<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    x: &Tensor,
) -> Result<()> {
    let x = input::<T>(x)?;
    kernels::copy_into(mutable_values::<T>(t, "copy_from")?, x, false, 1.0);
    Ok(())
}

pub(in crate::tensor) fn update_rotate<T: ExtendedFloat>(
    x: &mut ExclusiveTensor,
    y: &mut ExclusiveTensor,
    c: f64,
    s: f64,
) -> Result<()> {
    kernels::rotate(
        mutable_values::<T>(x, "rotate")?,
        mutable_values::<T>(y, "rotate")?,
        c,
        s,
    );
    Ok(())
}

pub(in crate::tensor) fn update_swap<T: ExtendedFloat>(
    x: &mut ExclusiveTensor,
    y: &mut ExclusiveTensor,
) -> Result<()> {
    kernels::swap(
        mutable_values::<T>(x, "swap")?,
        mutable_values::<T>(y, "swap")?,
    );
    Ok(())
}

pub(in crate::tensor) use kernels::givens;
