//! Device-independent, owned and borrowed host memory.
#![doc = include_str!("../README.md")]
pub mod allocator;
mod buffer;
mod dtype;
mod storage;
mod view;
pub use view::{BufferElement, BufferMut, BufferRef, checked_element_count};

pub use allocator::TensorAllocator;
pub use buffer::{AlignedBuffer, AlignedBufferBuilder, HOST_STORAGE_ALIGNMENT};
pub use dtype::{DType, WithDType};
pub use storage::{HostLayout, HostStorage, HostStorageMutRef, HostStorageRef};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("shape element count overflow")]
    ShapeElementCountOverflow,
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    BufferLength { expected: usize, actual: usize },
    #[error("buffer shape mismatch: expected {expected:?}, got {actual:?}")]
    BufferShape {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("buffer dtype mismatch: expected {expected:?}, got {actual:?}")]
    BufferDType { expected: DType, actual: DType },
    #[error("storage out of bounds")]
    StorageOutOfBounds,
    #[error("aligned allocation failed: {bytes} bytes with {alignment}-byte alignment")]
    AllocationFailed { bytes: usize, alignment: usize },

    #[error("aligned buffers do not support zero-sized element types")]
    UnsupportedZeroSizedType,

    #[error("aligned buffer is not fully initialized: initialized {initialized} of {len}")]
    UninitializedStorage { initialized: usize, len: usize },
}

mod allocation;
mod copy;
mod element;
mod materialize;
mod strided;
pub use allocation::{ones, zeros};
pub use copy::copy_logical;
pub use element::HostElement;
pub use strided::{StridedBufferRef, StridedIndex, StridedLayoutRef};

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_aligned(storage: &HostStorage) {
        match storage {
            HostStorage::U8(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
            HostStorage::U32(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
            HostStorage::I16(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
            HostStorage::I32(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
            HostStorage::I64(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
            HostStorage::BF16(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
            HostStorage::F16(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
            HostStorage::F32(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
            HostStorage::F64(data) => assert!(data.is_aligned_to(HOST_STORAGE_ALIGNMENT)),
        }
    }

    #[test]
    fn all_owned_host_storage_variants_are_aligned() {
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
            assert_aligned(&zeros(&[17], dtype).unwrap());
        }
    }
}
