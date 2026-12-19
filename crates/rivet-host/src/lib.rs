//! Device-independent, owned and borrowed host memory.
#![doc = include_str!("../README.md")]

mod allocation;
pub mod allocator;
mod buffer;
mod copy;
mod dtype;
#[cfg(test)]
mod element;
mod materialize;
mod storage;
mod strided;
mod view;

pub use crate::allocation::{ones, zeros};
pub use crate::allocator::TensorAllocator;
pub use crate::buffer::{AlignedBuffer, AlignedBufferBuilder, HOST_STORAGE_ALIGNMENT};
pub use crate::copy::copy_logical;
pub use crate::dtype::{DType, WithDType};
pub use crate::storage::{BufferView, BufferViewMut, HostBuffer, HostLayout};
pub use crate::strided::{StridedBufferRef, StridedIndex, StridedLayoutRef};
pub use crate::view::{BufferElement, BufferMut, BufferRef, checked_element_count};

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

#[cfg(test)]
mod tests {
    use crate::*;

    fn assert_aligned(storage: &HostBuffer) {
        assert!(
            storage
                .base_ptr()
                .addr()
                .is_multiple_of(HOST_STORAGE_ALIGNMENT)
        );
    }

    #[test]
    fn all_owned_buffer_variants_are_aligned() {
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
