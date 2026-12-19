//! CPU custom-call kernels and adapters for device-independent host storage.

#[macro_use]
mod bindings;
mod adapter;
pub use rivet_host::allocator;
pub(crate) use storage::copy::{AppendLayout, CopyLogical};
mod allocation;
pub(crate) mod kernels;
mod registry;
mod storage;

use adapter::{CpuInput, CpuOutput};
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
    CpuElement, HOST_STORAGE_ALIGNMENT, HostStorage, HostStorageMutRef, HostStorageRef,
};

/// Initialize the shared OpenBLAS runtime before any Rivet BLAS/LAPACK call.
/// Keep parallelism in the caller (Rayon, PJRT or data workers).
#[inline]
pub(crate) fn init_openblas() {
    use rivet_blas_sys::cblas::openblas::*;
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        // SAFETY: all Rivet entry points share this initialization barrier.
        // The thread limit is positive and never changed by Rivet afterwards.
        unsafe {
            if openblas_get_parallel() != OPENBLAS_SEQUENTIAL {
                openblas_set_num_threads(1);
            }
        }
    });
}

/// Linked OpenBLAS threading model and configured thread count.
pub fn openblas_info() -> (&'static str, usize) {
    use rivet_blas_sys::cblas::openblas::*;
    init_openblas();
    // SAFETY: configuration is complete and these queries take no pointers.
    let (model, count) = unsafe { (openblas_get_parallel(), openblas_get_num_threads()) };
    let name = match model {
        OPENBLAS_SEQUENTIAL => "serial",
        OPENBLAS_THREAD => "pthread",
        OPENBLAS_OPENMP => "openmp",
        _ => "unknown",
    };
    (name, count as usize)
}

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
