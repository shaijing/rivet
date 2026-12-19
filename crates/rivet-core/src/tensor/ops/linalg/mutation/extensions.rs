use crate::Layout;
use crate::backend::xla::PjrtBufferExt;
use crate::tensor::ops::RankOptions;
use crate::tensor::ops::linalg::mutation::*;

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
    Ok((
        expand_matrix(a, batch.dims())?,
        expand_matrix(b, batch.dims())?,
    ))
}

pub(crate) fn broadcast_inputs(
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

fn matrix_dims(t: &ExclusiveTensor) -> Result<[usize; 2]> {
    let [m, n] = *t.dims() else {
        return Err(Error::InvalidRank {
            expected: 2,
            actual: t.dims().len(),
        });
    };
    Ok([m, n])
}

pub(crate) fn update_batch<T: Blas + crate::TensorElement>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: &Tensor,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<()> {
    let op = if reduce { "addbmm" } else { "baddbmm" };
    let (a, b, shape) = broadcast_inputs(a, b, reduce)?;
    if t.shape() != &shape {
        return Err(Error::ShapeMismatchBinary {
            lhs: t.dims().to_vec(),
            rhs: shape.dims().to_vec(),
        });
    }
    let a = input::<T>(&a)?;
    let b = input::<T>(&b)?;
    T::batched_into(
        rivet_kernels::buffer::BufferMut::new(mutable_values::<T>(t, op)?, shape.dims())?,
        a,
        b,
        alpha,
        beta,
        reduce,
    )
    .map_err(Into::into)
}

pub(crate) fn update_gram<T: Blas + crate::TensorElement>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    transpose: bool,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a)?;
    T::gram_into(
        rivet_kernels::buffer::BufferMut::new(mutable_values::<T>(t, "gram")?, &dims)?,
        a,
        transpose,
    )
    .map_err(Into::into)
}

pub(crate) fn update_rank<T: Blas + crate::TensorElement>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: Option<&Tensor>,
    options: RankOptions,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a)?;
    let b = b.map(|b| input::<T>(b)).transpose()?;
    T::rank_update_into(
        rivet_kernels::buffer::BufferMut::new(mutable_values::<T>(t, "rank_update")?, &dims)?,
        a,
        b,
        options,
    )
    .map_err(Into::into)
}

pub(crate) fn update_mm<T: Blas + crate::TensorElement>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    b: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let a = input::<T>(a)?;
    let b = input::<T>(b)?;
    T::matmul_into(
        rivet_kernels::buffer::BufferMut::new(mutable_values::<T>(t, "addmm")?, &dims)?,
        a,
        b,
        alpha,
        beta,
    )
    .map_err(Into::into)
}

pub(crate) fn update_mv<T: Blas + crate::TensorElement>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    x: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let [m] = *t.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: t.dims().len(),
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
        vec![x.stride()?[0], 1],
        x.layout()?.start_offset(),
    )?;
    let x = StridedBufferRef::new(x.storage()?.as_slice::<T>()?, layout.as_ref())?;
    let a = input::<T>(a)?;
    T::matmul_into(
        rivet_kernels::buffer::BufferMut::new(mutable_values::<T>(t, "addmv")?, &[m, 1])?,
        a,
        x,
        alpha,
        beta,
    )
    .map_err(Into::into)
}

pub(crate) fn update_outer<T: Blas + crate::TensorElement>(
    t: &mut ExclusiveTensor,
    x: &Tensor,
    y: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let dims = matrix_dims(t)?;
    let x = input::<T>(x)?;
    let y = input::<T>(y)?;
    T::outer_into(
        rivet_kernels::buffer::BufferMut::new(mutable_values::<T>(t, "addr")?, &dims)?,
        x,
        y,
        alpha,
        beta,
    )
    .map_err(Into::into)
}

pub(crate) fn update_axpby<T: Blas + crate::TensorElement>(
    t: &mut ExclusiveTensor,
    alpha: f64,
    x: &Tensor,
    beta: f64,
) -> Result<()> {
    let x = input::<T>(x)?;
    T::axpby(mutable_values::<T>(t, "axpby")?, x, alpha, beta)?;
    Ok(())
}

pub(crate) fn update_copy<T: Blas + crate::TensorElement>(
    t: &mut ExclusiveTensor,
    x: &Tensor,
) -> Result<()> {
    let x = input::<T>(x)?;
    T::copy_into(mutable_values::<T>(t, "copy_from")?, x)?;
    Ok(())
}

pub(crate) fn update_rotate<T: Blas + crate::TensorElement>(
    x: &mut ExclusiveTensor,
    y: &mut ExclusiveTensor,
    c: f64,
    s: f64,
) -> Result<()> {
    T::rotate(
        mutable_values::<T>(x, "rotate")?,
        mutable_values::<T>(y, "rotate")?,
        c,
        s,
    )?;
    Ok(())
}

pub(crate) fn update_swap<T: Blas + crate::TensorElement>(
    x: &mut ExclusiveTensor,
    y: &mut ExclusiveTensor,
) -> Result<()> {
    T::swap(
        mutable_values::<T>(x, "swap")?,
        mutable_values::<T>(y, "swap")?,
    )?;
    Ok(())
}
