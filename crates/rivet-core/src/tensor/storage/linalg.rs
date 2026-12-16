use crate::backend::native::buffer::AlignedBuffer;
use crate::backend::native::kernels::linalg::{self, Input, LinearFloat};
use crate::backend::native::kernels::matmul::f16_batched;
use crate::{
    CpuStorage, Error, ExclusiveTensor, MatrixSide, Result, Shape, Storage, Tensor, TensorElement,
    TriangularOptions,
};

// Choose the backend and scalar type once per operation, before entering the kernel.
macro_rules! dispatch {
    ($tensor:expr, $op:literal, $fun:ident $(, $arg:expr)*) => {
        $crate::tensor::storage::linalg::dispatch_typed!(
            $tensor.storage(), $tensor.dtype(), $op, $fun $(, $arg)*
        )
    }
}

macro_rules! dispatch_exclusive {
    ($tensor:expr, $op:literal, $fun:ident $(, $arg:expr)*) => {
        $crate::tensor::storage::linalg::dispatch_typed!(
            &$tensor.storage, $tensor.dtype, $op, $fun $(, $arg)*
        )
    }
}

macro_rules! dispatch_typed {
    ($storage:expr, $dtype:expr, $op:literal, $fun:ident $(, $arg:expr)*) => {
        match $storage {
            $crate::Storage::Cpu(_) => match $dtype {
                $crate::DType::F32 => $crate::tensor::storage::linalg::$fun::<f32>($($arg),*),
                $crate::DType::F64 => $crate::tensor::storage::linalg::$fun::<f64>($($arg),*),
                dtype => Err($crate::Error::UnsupportedDTypeForOp { op: $op, dtype }),
            }
        }
    }
}
pub(in crate::tensor) use {dispatch, dispatch_exclusive, dispatch_typed};

fn input<T: TensorElement>(tensor: &Tensor) -> Result<Input<'_, T>> {
    Input::new(tensor.storage().as_slice()?, tensor.layout())
}

fn finish<T: LinearFloat>(output: AlignedBuffer<T>, shape: impl Into<Shape>) -> Result<Tensor> {
    Tensor::from_exact_owned_storage(
        Storage::Cpu(CpuStorage::from_aligned_buffer(output)),
        shape.into(),
    )
}

pub(in crate::tensor) fn broadcast_matmul(
    lhs_tensor: &Tensor,
    rhs: &Tensor,
    shape: Shape,
) -> Result<Tensor> {
    match (lhs_tensor.storage(), rhs.storage()) {
        (Storage::Cpu(CpuStorage::F16(lhs)), Storage::Cpu(CpuStorage::F16(rhs_values))) => {
            let output = f16_batched(lhs, lhs_tensor.layout(), rhs_values, rhs.layout())?;
            Tensor::from_exact_owned_storage(Storage::Cpu(CpuStorage::F16(output)), shape)
        }
        (Storage::Cpu(_), Storage::Cpu(_)) => {
            dispatch!(
                lhs_tensor,
                "broadcast_matmul",
                batched,
                lhs_tensor,
                rhs,
                shape
            )
        }
    }
}

pub(in crate::tensor) fn addmm<T: LinearFloat>(
    add: &Tensor,
    lhs: &Tensor,
    rhs: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<Tensor> {
    let output = linalg::addmm::<T>(input(lhs)?, input(rhs)?, Some(input(add)?), alpha, beta)?;
    finish(output, (lhs.dims()[0], rhs.dims()[1]))
}

pub(in crate::tensor) fn addmv<T: LinearFloat>(
    add: &Tensor,
    matrix: &Tensor,
    vector: &Tensor,
    alpha: f64,
    beta: f64,
) -> Result<Tensor> {
    let output = linalg::addmv::<T>(input(matrix)?, input(vector)?, input(add)?, alpha, beta)?;
    finish(output, add.dims()[0])
}

pub(in crate::tensor) fn outer<T: LinearFloat>(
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

pub(in crate::tensor) fn norm_l1<T: LinearFloat>(tensor: &Tensor) -> Result<Tensor> {
    finish(linalg::norm_l1::<T>(input(tensor)?)?, ())
}

pub(in crate::tensor) fn gram<T: LinearFloat>(tensor: &Tensor, transpose: bool) -> Result<Tensor> {
    let output = linalg::gram::<T>(input(tensor)?, transpose)?;
    let size = tensor.dims()[usize::from(transpose)];
    finish(output, (size, size))
}

pub(in crate::tensor) fn symmetric<T: LinearFloat>(
    matrix: &Tensor,
    rhs: &Tensor,
    upper: bool,
) -> Result<Tensor> {
    let output = linalg::symmetric::<T>(input(matrix)?, input(rhs)?, upper)?;
    finish(output, (matrix.dims()[0], rhs.dims()[1]))
}

pub(in crate::tensor) fn triangular<T: LinearFloat>(
    matrix: &Tensor,
    rhs: &Tensor,
    upper: bool,
    unit: bool,
) -> Result<Tensor> {
    let output = linalg::triangular::<T>(input(matrix)?, input(rhs)?, upper, unit)?;
    finish(output, (matrix.dims()[0], rhs.dims()[1]))
}

pub(in crate::tensor) fn batched<T: LinearFloat>(
    lhs: &Tensor,
    rhs: &Tensor,
    shape: Shape,
) -> Result<Tensor> {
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

pub(in crate::tensor) fn update_axpy<T: LinearFloat>(
    tensor: &mut ExclusiveTensor,
    alpha: f64,
    x: &Tensor,
) -> Result<()> {
    let x = input::<T>(x)?;
    linalg::axpy(mutable_values::<T>(tensor, "axpy")?, x, alpha);
    Ok(())
}

pub(in crate::tensor) fn update_scale<T: LinearFloat>(
    tensor: &mut ExclusiveTensor,
    alpha: f64,
) -> Result<()> {
    linalg::scale(mutable_values::<T>(tensor, "scale")?, alpha);
    Ok(())
}

mod batch;
mod extensions;
pub(in crate::tensor) use batch::*;
pub(in crate::tensor) use extensions::*;
