//! Convert tensor operands into linear algebra inputs and publish results.

use rivet_kernels::buffer::StridedBufferRef;
use rivet_kernels::linalg::Blas;

use crate::backend::xla::PjrtViewExt;
use crate::{
    Error, ExclusiveTensor, MatrixSide, Result, Shape, Tensor, TensorElement, TriangularOptions,
};

mod writes;
// Specialize the scalar once outside the hot loop.
macro_rules! linear {
    ($dtype:expr, $op:expr, $fun:ident $(, $arg:expr)* $(,)?) => {
        match $dtype {
            $crate::DType::F32 => super::$fun::<f32>($($arg),*),
            $crate::DType::F64 => super::$fun::<f64>($($arg),*),
            dtype => Err($crate::Error::UnsupportedDTypeForOp { op: $op, dtype }),
        }
    }
}

pub(crate) use linear;

fn input<T: TensorElement>(tensor: &Tensor) -> Result<StridedBufferRef<'_, T>> {
    Ok(StridedBufferRef::new(
        tensor.storage()?.as_slice()?,
        tensor.layout()?,
    )?)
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

fn mutable_values<'a, T: TensorElement>(
    tensor: &'a mut ExclusiveTensor,
    op: &'static str,
) -> Result<&'a mut [T]> {
    let (storage, layout) = tensor.storage_and_layout_mut();
    if !layout.is_contiguous() {
        return Err(Error::UnsupportedLayoutForOp { op });
    }
    if storage.dtype() != T::DTYPE {
        return Err(Error::UnexpectedDType {
            expected: T::DTYPE,
            actual: storage.dtype(),
        });
    }
    if storage.is_empty() {
        return Ok(&mut []);
    }
    let values: &mut [T] = bytemuck::try_cast_slice_mut(storage.bytes_mut()?)
        .map_err(|_| Error::StorageOutOfBounds)?;
    layout.validate_for_storage(values.len())?;
    let count = layout.checked_elem_count()?;
    if count == 0 {
        return Ok(&mut values[..0]);
    }
    let start = layout.start_offset();
    Ok(&mut values[start..start + count])
}

pub(crate) fn update_axpy<T: Blas + crate::TensorElement>(
    tensor: &mut ExclusiveTensor,
    alpha: f64,
    x: &Tensor,
) -> Result<()> {
    let x = input::<T>(x)?;
    T::axpy(mutable_values::<T>(tensor, "axpy")?, x, alpha)?;
    Ok(())
}

pub(crate) fn update_scale<T: Blas + crate::TensorElement>(
    tensor: &mut ExclusiveTensor,
    alpha: f64,
) -> Result<()> {
    T::scale(mutable_values::<T>(tensor, "scale")?, alpha)?;
    Ok(())
}

mod batch;
mod extensions;
pub(crate) use crate::tensor::ops::linalg::mutation::batch::*;
pub(crate) use crate::tensor::ops::linalg::mutation::extensions::*;
