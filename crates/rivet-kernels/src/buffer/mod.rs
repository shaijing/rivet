//! Generic aligned allocations and checked slice views used by standalone kernels.
mod aligned;
pub mod allocator;
mod copy;
mod strided;
mod view;

pub use crate::buffer::aligned::{AlignedBuffer, AlignedBufferBuilder, HOST_STORAGE_ALIGNMENT};
pub use crate::buffer::allocator::TensorAllocator;
pub use crate::buffer::copy::copy_logical;
pub use crate::buffer::strided::{StridedBufferRef, StridedIndex, StridedLayoutRef};
pub use crate::buffer::view::{BufferMut, BufferRef, checked_element_count};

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
    #[error("storage out of bounds")]
    StorageOutOfBounds,
    #[error("aligned allocation failed: {bytes} bytes with {alignment}-byte alignment")]
    AllocationFailed { bytes: usize, alignment: usize },

    #[error("aligned buffers do not support zero-sized element types")]
    UnsupportedZeroSizedType,

    #[error("aligned buffer is not fully initialized: initialized {initialized} of {len}")]
    UninitializedStorage { initialized: usize, len: usize },
}
