//! CPU execution for registered operations.
pub(crate) mod linear;
pub(crate) mod typed;

use crate::{CpuStorage, Result, Storage, Tensor};

pub(super) fn native_input(tensor: &Tensor) -> super::CpuInput<'_> {
    match tensor.storage() {
        Storage::Cpu(storage) => super::CpuInput {
            storage,
            layout: tensor.layout(),
        },
    }
}

pub(super) fn native_output((storage, shape): super::CpuOutput) -> Result<Tensor> {
    Tensor::from_exact_owned_storage(Storage::Cpu(storage), shape)
}

pub(super) type StorageResult = Result<(CpuStorage, Option<CpuStorage>)>;
