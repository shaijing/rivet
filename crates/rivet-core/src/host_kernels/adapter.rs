//! Borrow host storage and publish finished allocations.

use super::HostElement;
use crate::{DType, HostStorage, LayoutRef, OpId, PjrtStorage, Result, Tensor};

pub(super) fn host_input(tensor: &Tensor) -> Result<HostInput<'_>> {
    Ok(HostInput {
        storage: tensor.storage()?.host()?,
        layout: tensor.layout()?,
    })
}

pub(super) fn host_output((storage, shape): HostOutput) -> Result<Tensor> {
    Tensor::from_exact_owned_storage(PjrtStorage::from_host(storage), shape)
}

pub(super) type StorageResult = Result<(HostStorage, Option<HostStorage>)>;

pub(super) fn parts(x: &Tensor) -> Result<(&HostStorage, LayoutRef<'_>)> {
    let input = host_input(x)?;
    Ok((input.storage, input.layout))
}

pub(super) fn invalid_params(id: OpId) -> crate::Error {
    crate::Error::InvalidArgument {
        op: id.name(),
        reason: "incompatible operation parameters or operand access",
    }
}

pub(super) fn finish(values: HostStorage, shape: crate::Shape, dtype: DType) -> Result<Tensor> {
    if values.dtype() != dtype {
        return Err(crate::Error::UnexpectedDType {
            expected: dtype,
            actual: values.dtype(),
        });
    }
    host_output((values, shape))
}

pub(super) fn finish_pair(
    op: OpId,
    (values, aux): (HostStorage, Option<HostStorage>),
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

/// Borrowed input to a host kernel. Layout offsets are relative to the whole allocation.
#[derive(Clone, Copy)]
pub(super) struct HostInput<'a> {
    pub storage: &'a HostStorage,
    pub layout: LayoutRef<'a>,
}

impl<'a> HostInput<'a> {
    pub(super) fn dtype(self) -> DType {
        self.storage.dtype()
    }
    pub(super) fn values<T: HostElement>(self) -> Result<&'a [T]> {
        T::host_storage_as_slice(self.storage)
    }
}

/// A newly allocated contiguous output and its logical shape.
pub(super) type HostOutput = (HostStorage, crate::Shape);

/// Adapt strided reference inputs to the same single-output kernel used by
/// PJRT. The custom call itself already has dense inputs and bypasses this.
pub(super) fn dense(
    id: OpId,
    xs: &[&Tensor],
    params: &crate::OpParams,
    spec: crate::TensorSpec,
) -> Result<Tensor> {
    use crate::backend::xla::dense::{Input, Output, run};
    let host = xs
        .iter()
        .map(|x| x.host_buffer())
        .collect::<Result<Vec<_>>>()?;
    let inputs = xs
        .iter()
        .zip(&host)
        .map(|(x, b)| Input {
            spec: x.spec(),
            data: b.storage().as_ref(),
        })
        .collect::<Vec<_>>();
    let mut data = super::zeros(&spec.shape, spec.dtype)?;
    run(
        id,
        params,
        &inputs,
        &mut [Output {
            dims: spec.dims(),
            data: data.as_mut(),
        }],
    )?;
    host_output((data, spec.shape))
}
