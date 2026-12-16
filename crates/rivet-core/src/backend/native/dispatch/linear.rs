use crate::backend::native::buffer::AlignedBuffer;
use crate::backend::native::kernels::linalg::{self, Input, LinearFloat};
use crate::backend::native::kernels::matmul::f16_batched;
use crate::{
    CpuStorage, Error, ExclusiveTensor, MatrixSide, Result, Shape, Storage, Tensor, TensorElement,
    TriangularOptions,
};

// KernelDef selects the implementation. Specialize the scalar once outside the hot loop.
macro_rules! linear {
    ($dtype:expr, $op:expr, $fun:ident $(, $arg:expr)* $(,)?) => {
        match $dtype {
            $crate::DType::F32 => $crate::backend::native::dispatch::linear::$fun::<f32>($($arg),*),
            $crate::DType::F64 => $crate::backend::native::dispatch::linear::$fun::<f64>($($arg),*),
            dtype => Err($crate::Error::UnsupportedDTypeForOp { op: $op, dtype }),
        }
    }
}

// Typed destination-writing APIs also use the same scalar specialization.
macro_rules! dispatch_exclusive {
    ($tensor:expr, $op:literal, $fun:ident $(, $arg:expr)*) => {
        $crate::backend::native::dispatch::linear::linear!($tensor.dtype, $op, $fun $(, $arg)*)
    }
}
pub(crate) use {dispatch_exclusive, linear};

fn input<T: TensorElement>(tensor: &Tensor) -> Result<Input<'_, T>> {
    Input::new(tensor.storage().as_slice()?, tensor.layout())
}

fn finish<T: LinearFloat>(output: AlignedBuffer<T>, shape: impl Into<Shape>) -> Result<Tensor> {
    super::native_output((CpuStorage::from_aligned_buffer(output), shape.into()))
}

pub(crate) fn broadcast_matmul(lhs_tensor: &Tensor, rhs: &Tensor, shape: Shape) -> Result<Tensor> {
    let depth = lhs_tensor.dims()[lhs_tensor.rank() - 1];
    if shape.dims().contains(&0) || depth == 0 {
        return Tensor::zeros(shape, lhs_tensor.dtype(), lhs_tensor.device());
    }
    if super::native_input(lhs_tensor)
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
    if let (Storage::Cpu(CpuStorage::F16(a)), Storage::Cpu(CpuStorage::F16(b))) =
        (lhs.storage(), rhs.storage())
    {
        let output = f16_batched(a, lhs.layout(), b, rhs.layout())?;
        return super::native_output((CpuStorage::F16(output), shape));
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
    if !tensor.layout.is_contiguous() {
        return Err(Error::UnsupportedLayoutForOp { op });
    }
    let storage = &mut tensor.storage;
    let values = storage.as_mut_slice::<T>()?;
    tensor.layout.validate_for_storage(values.len())?;
    let count = tensor.layout.checked_elem_count()?;
    if count == 0 {
        return Ok(&mut values[..0]);
    }
    let start = tensor.layout.start_offset();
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
