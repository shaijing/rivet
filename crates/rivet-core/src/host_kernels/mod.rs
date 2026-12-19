//! Host kernels and adapters for device-independent host storage.

#[macro_use]
mod bindings;
mod adapter;
pub(crate) mod dense;
pub use rivet_host::allocator;
pub(crate) use storage::copy::{AppendLayout, CopyLogical};
mod allocation;
pub(crate) mod kernels;
mod registry;
mod storage;

use adapter::{HostInput, HostOutput};
pub(crate) use storage::{AlignedBuffer, AlignedBufferBuilder, CloneHost, IntoHostStorageBuffer};

pub use crate::tensor::ops::element::{BinaryElement, CmpElement, ReduceElement, UnaryElement};
pub(crate) use allocation::{ones, zeros};
pub use allocator::TensorAllocator;

/// An internal helper for host data movement or a PJRT CPU callback.
/// There is no CPU device object or runtime kernel lookup.
pub(crate) trait HostCall: crate::tensor::ops::typed::KernelSpec {
    fn host_call(args: Self::Args<'_>) -> Self::Return;
}
pub(crate) use registry::supported_dtypes;
pub use storage::{
    HOST_STORAGE_ALIGNMENT, HostElement, HostStorage, HostStorageMutRef, HostStorageRef,
};

pub(crate) use rivet_kernels::lapack::init_openblas;
pub use rivet_kernels::lapack::openblas_info;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Shape};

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
            assert_aligned(&zeros(&Shape::from(17), dtype).unwrap());
        }
    }
}
