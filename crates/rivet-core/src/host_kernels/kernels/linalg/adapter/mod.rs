//! Convert tensor operands into linear algebra inputs and publish results.
use super::matmul::MatmulOps;
use super::matmul::f16_batched;
use crate::host_kernels::AlignedBuffer;
use crate::host_kernels::kernels::linalg::{self, Input, LinearFloat};
use crate::{
    Error, ExclusiveTensor, HostStorage, MatrixSide, Result, Shape, Tensor, TensorElement,
    TriangularOptions,
};

// Specialize the scalar once outside the hot loop.
macro_rules! linear {
    ($dtype:expr, $op:expr, $fun:ident $(, $arg:expr)* $(,)?) => {
        match $dtype {
            $crate::DType::F32 => $crate::host_kernels::kernels::linalg::adapter::$fun::<f32>($($arg),*),
            $crate::DType::F64 => $crate::host_kernels::kernels::linalg::adapter::$fun::<f64>($($arg),*),
            dtype => Err($crate::Error::UnsupportedDTypeForOp { op: $op, dtype }),
        }
    }
}

pub(crate) use linear;

fn input<T: TensorElement>(tensor: &Tensor) -> Result<Input<'_, T>> {
    Input::new(tensor.storage()?.as_slice()?, tensor.layout()?)
}

pub(super) fn finish<T: LinearFloat>(
    output: AlignedBuffer<T>,
    shape: impl Into<Shape>,
) -> Result<Tensor> {
    crate::host_kernels::adapter::host_output((
        crate::host_kernels::IntoHostStorageBuffer::into_host_storage_buffer(output),
        shape.into(),
    ))
}

pub(crate) fn broadcast_matmul(lhs_tensor: &Tensor, rhs: &Tensor, shape: Shape) -> Result<Tensor> {
    let depth = lhs_tensor.dims()[lhs_tensor.rank() - 1];
    if shape.dims().contains(&0) || depth == 0 {
        return Tensor::zeros(shape, lhs_tensor.dtype(), lhs_tensor.device());
    }
    if crate::host_kernels::adapter::host_input(lhs_tensor)?
        .storage
        .matmul_requires_f32(depth)
    {
        return broadcast_matmul(
            &lhs_tensor.to_dtype(crate::DType::F32)?,
            &rhs.to_dtype(crate::DType::F32)?,
            shape,
        )?
        .to_dtype(lhs_tensor.dtype());
    }
    let batch = &shape.dims()[..shape.rank() - 2];
    let lhs = expand_matrix(lhs_tensor, batch)?;
    let rhs = expand_matrix(rhs, batch)?;
    if let (HostStorage::F16(a), HostStorage::F16(b)) =
        (lhs.storage()?.host()?, rhs.storage()?.host()?)
    {
        let output = f16_batched(a, lhs.layout()?, b, rhs.layout()?)?;
        return crate::host_kernels::adapter::host_output((HostStorage::F16(output), shape));
    }
    linear!(lhs.dtype(), "broadcast_matmul", batched, &lhs, &rhs, shape)
}

fn expand_matrix(input: &Tensor, batch: &[usize]) -> Result<Tensor> {
    let split = input.rank() - 2;
    if input.dims()[..split] == *batch {
        return Ok(input.clone());
    }
    let mut dims = Vec::with_capacity(batch.len() + 2);
    dims.extend_from_slice(batch);
    dims.extend_from_slice(&input.dims()[split..]);
    input.broadcast_as(dims)
}

pub(crate) fn addmm<T: LinearFloat>(
    add: &Tensor,
    lhs: &Tensor,
    rhs: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<Tensor> {
    let output = linalg::addmm::<T>(input(lhs)?, input(rhs)?, Some(input(add)?), alpha, beta)?;
    finish(output, (lhs.dims()[0], rhs.dims()[1]))
}

pub(crate) fn addmv<T: LinearFloat>(
    add: &Tensor,
    matrix: &Tensor,
    vector: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<Tensor> {
    let output = linalg::addmv::<T>(input(matrix)?, input(vector)?, input(add)?, alpha, beta)?;
    finish(output, add.dims()[0])
}

pub(crate) fn outer<T: LinearFloat>(
    x: &Tensor,
    y: &Tensor,
    add: Option<&Tensor>,
    alpha: f64,
    beta: f64,
) -> Result<Tensor> {
    let output = linalg::outer::<T>(
        input(x)?,
        input(y)?,
        add.map(|tensor| input(tensor)).transpose()?,
        alpha,
        beta,
    )?;
    finish(output, (x.dims()[0], y.dims()[0]))
}

pub(crate) fn norm_l1<T: LinearFloat>(tensor: &Tensor) -> Result<Tensor> {
    finish(linalg::norm_l1::<T>(input(tensor)?)?, ())
}

pub(crate) fn gram<T: LinearFloat>(tensor: &Tensor, transpose: bool) -> Result<Tensor> {
    let output = linalg::gram::<T>(input(tensor)?, transpose)?;
    let size = tensor.dims()[usize::from(transpose)];
    finish(output, (size, size))
}

pub(crate) fn symmetric<T: LinearFloat>(
    matrix: &Tensor,
    rhs: &Tensor,
    upper: bool,
) -> Result<Tensor> {
    let output = linalg::symmetric::<T>(input(matrix)?, input(rhs)?, upper)?;
    finish(output, (matrix.dims()[0], rhs.dims()[1]))
}

pub(crate) fn triangular<T: LinearFloat>(
    matrix: &Tensor,
    rhs: &Tensor,
    upper: bool,
    unit: bool,
) -> Result<Tensor> {
    let output = linalg::triangular::<T>(input(matrix)?, input(rhs)?, upper, unit)?;
    finish(output, (matrix.dims()[0], rhs.dims()[1]))
}

pub(crate) fn batched<T: LinearFloat>(lhs: &Tensor, rhs: &Tensor, shape: Shape) -> Result<Tensor> {
    finish(linalg::batched::<T>(input(lhs)?, input(rhs)?)?, shape)
}

fn mutable_values<'a, T: TensorElement>(
    tensor: &'a mut ExclusiveTensor,
    op: &'static str,
) -> Result<&'a mut [T]> {
    let (storage, layout) = tensor.storage_and_layout_mut();
    if !layout.is_contiguous() {
        return Err(Error::UnsupportedLayoutForOp { op });
    }
    let values = storage.as_mut_slice::<T>()?;
    layout.validate_for_storage(values.len())?;
    let count = layout.checked_elem_count()?;
    if count == 0 {
        return Ok(&mut values[..0]);
    }
    let start = layout.start_offset();
    Ok(&mut values[start..start + count])
}

pub(crate) fn update_axpy<T: LinearFloat>(
    tensor: &mut ExclusiveTensor,
    alpha: f64,
    x: &Tensor,
) -> Result<()> {
    let x = input::<T>(x)?;
    linalg::axpy(mutable_values::<T>(tensor, "axpy")?, x, alpha);
    Ok(())
}

pub(crate) fn update_scale<T: LinearFloat>(tensor: &mut ExclusiveTensor, alpha: f64) -> Result<()> {
    linalg::scale(mutable_values::<T>(tensor, "scale")?, alpha);
    Ok(())
}

mod batch;
mod extensions;
pub(crate) use batch::*;
pub(crate) use extensions::*;
