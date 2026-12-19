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
