//! Borrow CPU storage and publish finished allocations.

use super::CpuElement;
use crate::{CpuStorage, DType, LayoutRef, OpId, Result, Storage, Tensor};

pub(super) fn native_input(tensor: &Tensor) -> Result<CpuInput<'_>> {
    Ok(match tensor.storage()? {
        #[cfg(feature = "xla")]
        Storage::Xla(_) => return Err(crate::Error::DeviceMismatch),
        #[cfg(feature = "cuda")]
        Storage::Cuda(_) => unreachable!("CPU kernel received CUDA storage"),
        Storage::Cpu(storage) => CpuInput {
            storage,
            layout: tensor.layout()?,
        },
    })
}

pub(super) fn native_output((storage, shape): CpuOutput) -> Result<Tensor> {
    Tensor::from_exact_owned_storage(Storage::Cpu(storage), shape)
}

pub(super) type StorageResult = Result<(CpuStorage, Option<CpuStorage>)>;

pub(super) fn parts(x: &Tensor) -> Result<(&CpuStorage, LayoutRef<'_>)> {
    let input = native_input(x)?;
    Ok((input.storage, input.layout))
}

pub(super) fn invalid_params(id: OpId) -> crate::Error {
    crate::Error::InvalidArgument {
        op: id.name(),
        reason: "incompatible operation parameters or operand access",
    }
}

pub(super) fn finish(values: CpuStorage, shape: crate::Shape, dtype: DType) -> Result<Tensor> {
    if values.dtype() != dtype {
        return Err(crate::Error::UnexpectedDType {
            expected: dtype,
            actual: values.dtype(),
        });
    }
    native_output((values, shape))
}

pub(super) fn finish_pair(
    op: OpId,
    (values, aux): (CpuStorage, Option<CpuStorage>),
    shape: crate::Shape,
    dtype: DType,
    aux_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let aux = aux.ok_or_else(|| crate::Error::UnsupportedBackendOperation { op: op.name() })?;
    Ok((
        finish(values, shape.clone(), dtype)?,
        finish(aux, shape, aux_dtype)?,
    ))
}

/// Borrowed input to a native kernel. Layout offsets are relative to the whole allocation.
#[derive(Clone, Copy)]
pub(super) struct CpuInput<'a> {
    pub storage: &'a CpuStorage,
    pub layout: LayoutRef<'a>,
}

impl<'a> CpuInput<'a> {
    pub(super) fn dtype(self) -> DType {
        self.storage.dtype()
    }
    pub(super) fn values<T: CpuElement>(self) -> Result<&'a [T]> {
        T::cpu_storage_as_slice(self.storage)
    }
}

/// A newly allocated contiguous output and its logical shape.
pub(super) type CpuOutput = (CpuStorage, crate::Shape);
