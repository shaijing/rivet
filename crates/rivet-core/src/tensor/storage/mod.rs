//! Logical storage and exhaustive dispatch to concrete backend implementations.
pub(super) mod advanced;
pub(super) mod contractions;
mod elementwise;
mod index;
mod join;
pub(super) mod linalg;
pub(super) mod masks;
mod matmul;
mod numerics;
mod ordering;
mod padding;
mod reductions;
pub(super) mod spatial;
pub(super) mod spectral;
mod transfer;

use crate::backend::{BackendStorage, CpuStorage};
use crate::{DType, Device, Layout, Result, TensorElement};

/// Backend storage. Storage itself is deliberately not `Clone`; cloning an
/// allocation is explicit through `try_clone`.
#[derive(Debug)]
pub enum Storage {
    Cpu(CpuStorage),
}

impl Storage {
    pub(super) fn base_ptr(&self) -> *const u8 {
        match self {
            Storage::Cpu(storage) => storage.base_ptr(),
        }
    }

    pub(super) fn base_alignment(&self) -> usize {
        match self {
            Storage::Cpu(storage) => storage.base_alignment(),
        }
    }

    pub(super) fn effective_alignment(&self, layout: &Layout) -> Result<usize> {
        match self {
            Storage::Cpu(storage) => storage.effective_alignment(layout),
        }
    }

    pub(in crate::tensor) fn as_slice<T: TensorElement>(&self) -> Result<&[T]> {
        match self {
            Self::Cpu(data) => T::cpu_storage_as_slice(data),
        }
    }

    pub(in crate::tensor) fn as_mut_slice<T: TensorElement>(&mut self) -> Result<&mut [T]> {
        match self {
            Self::Cpu(data) => T::cpu_storage_as_mut_slice(data),
        }
    }

    // Keep backend matches explicit. Adding a new storage variant must add a
    // deliberate implementation branch to every operation rather than
    // silently falling back to the CPU backend.

    /// Returns whether this backend can be handed to a mutable external
    /// consumer after all Rivet aliases have been removed.
    ///
    /// Read-only and externally owned backends must not be exposed through an
    /// ownership-transferring mutable interface, even when their `Arc` count
    /// happens to be one.
    pub fn can_transfer_exclusively(&self) -> bool {
        matches!(self, Self::Cpu(_))
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::Cpu(storage) => storage.dtype(),
        }
    }

    pub fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
        }
    }

    pub fn same_device(&self, rhs: &Self) -> bool {
        self.device().same_device(&rhs.device())
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Cpu(storage) => storage.len(),
        }
    }

    /// Whether the backing allocation contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn try_clone(&self, layout: &Layout) -> Result<Self> {
        match self {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.try_clone(layout)?)),
        }
    }

    /// Convert/materialize a logical layout into contiguous storage.
    pub fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        match self {
            Self::Cpu(storage) => Ok(Self::Cpu(BackendStorage::to_dtype(storage, layout, dtype)?)),
        }
    }
}

fn native_input(tensor: &crate::Tensor) -> crate::backend::native::CpuInput<'_> {
    match tensor.storage() {
        Storage::Cpu(storage) => crate::backend::native::CpuInput {
            storage,
            layout: tensor.layout(),
        },
    }
}

fn native_output((storage, shape): crate::backend::native::CpuOutput) -> Result<crate::Tensor> {
    crate::Tensor::from_exact_owned_storage(Storage::Cpu(storage), shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use crate::backend::{BackendDevice, CpuDevice};

    #[test]
    fn storage_keeps_the_cpu_payload_size() {
        assert_eq!(
            std::mem::size_of::<Storage>(),
            std::mem::size_of::<CpuStorage>(),
            "the storage dispatch boundary must not enlarge CPU allocations",
        );
    }

    #[test]
    fn cpu_storage_metadata_matches_the_logical_device() {
        let backend = CpuDevice;
        let shape = Shape::from(3);
        for dtype in [
            DType::U8,
            DType::U32,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::BF16,
            DType::F16,
            DType::F32,
            DType::F64,
        ] {
            let storage = Storage::Cpu(backend.zeros(&shape, dtype).unwrap());
            assert_eq!(storage.dtype(), dtype);
            assert!(storage.device().same_device(&Device::Cpu));
            assert!(storage.same_device(&storage));
        }
    }
}
