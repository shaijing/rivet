//! Borrow CPU storage and publish finished allocations.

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

pub(super) fn parts(x: &Tensor) -> (&CpuStorage, &crate::Layout) {
    let input = native_input(x);
    (input.storage, input.layout)
}
