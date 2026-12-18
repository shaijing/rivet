//! Logical allocation, layout access and device transfers.
mod transfer;

use crate::backend::{BackendStorage, native::CpuStorage};
use crate::{DType, Device, LayoutRef, Result, TensorElement};

/// Backend storage. Storage itself is deliberately not `Clone`; cloning an
/// allocation is explicit through `try_clone`.
#[derive(Debug)]
pub enum Storage {
    Cpu(CpuStorage),
    #[cfg(feature = "xla")]
    Xla(Box<crate::backend::xla::XlaStorage>),
    #[cfg(feature = "cuda")]
    Cuda(Box<crate::CudaStorage>),
}

impl Storage {
    pub(super) fn base_ptr(&self) -> *const u8 {
        match self {
            Storage::Cpu(storage) => storage.base_ptr(),
            #[cfg(feature = "xla")]
            Self::Xla(_) => std::ptr::null(),
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => std::ptr::null(),
        }
    }

    pub(super) fn base_alignment(&self) -> usize {
        match self {
            Storage::Cpu(storage) => storage.base_alignment(),
            #[cfg(feature = "xla")]
            Self::Xla(_) => 1,
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => 1,
        }
    }

    pub(super) fn effective_alignment(&self, layout: LayoutRef<'_>) -> Result<usize> {
        match self {
            Storage::Cpu(storage) => storage.effective_alignment(layout),
            #[cfg(feature = "xla")]
            Self::Xla(_) => Ok(1),
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Ok(1),
        }
    }

    pub(crate) fn as_slice<T: TensorElement>(&self) -> Result<&[T]> {
        match self {
            Self::Cpu(data) => T::cpu_storage_as_slice(data),
            #[cfg(feature = "xla")]
            Self::Xla(_) => Err(crate::Error::UnsupportedBackendOperation { op: "CPU slice" }),
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Err(crate::Error::UnsupportedBackendOperation { op: "CPU slice" }),
        }
    }

    pub(crate) fn as_mut_slice<T: TensorElement>(&mut self) -> Result<&mut [T]> {
        match self {
            Self::Cpu(data) => T::cpu_storage_as_mut_slice(data),
            #[cfg(feature = "xla")]
            Self::Xla(_) => Err(crate::Error::UnsupportedBackendOperation {
                op: "mutable CPU slice",
            }),
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => Err(crate::Error::UnsupportedBackendOperation {
                op: "mutable CPU slice",
            }),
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
            #[cfg(feature = "xla")]
            Self::Xla(x) => x.dtype(),
            #[cfg(feature = "cuda")]
            Self::Cuda(gpu) => gpu.dtype(),
        }
    }

    pub fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
            #[cfg(feature = "xla")]
            Self::Xla(x) => x.device(),
            #[cfg(feature = "cuda")]
            Self::Cuda(gpu) => Device::Cuda(gpu.device().index),
        }
    }

    pub fn same_device(&self, rhs: &Self) -> bool {
        self.device().same_device(&rhs.device())
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Cpu(storage) => storage.len(),
            #[cfg(feature = "xla")]
            Self::Xla(x) => x.len(),
            #[cfg(feature = "cuda")]
            Self::Cuda(gpu) => gpu.len,
        }
    }

    /// Whether the backing allocation contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn try_clone(&self, layout: LayoutRef<'_>) -> Result<Self> {
        match self {
            Self::Cpu(storage) => Ok(Self::Cpu(storage.try_clone(layout)?)),
            #[cfg(feature = "xla")]
            Self::Xla(x) => x.copy_all(layout),
            #[cfg(feature = "cuda")]
            Self::Cuda(gpu) => Ok(gpu.try_clone(layout)?.storage()),
        }
    }

    /// Convert/materialize a logical layout into contiguous storage.
    pub fn to_dtype(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self> {
        match self {
            Self::Cpu(storage) => Ok(Self::Cpu(BackendStorage::to_dtype(storage, layout, dtype)?)),
            #[cfg(feature = "xla")]
            Self::Xla(_) => Err(crate::Error::UnsupportedBackendOperation {
                op: "XLA cast (use JIT)",
            }),
            #[cfg(feature = "cuda")]
            Self::Cuda(gpu) => Ok(gpu.to_dtype(layout, dtype)?.storage()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use crate::backend::{BackendDevice, native::CpuDevice};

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
