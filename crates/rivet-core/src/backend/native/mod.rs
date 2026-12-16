//! Native CPU allocation, storage and typed kernels.

#[macro_use]
mod registry;
pub use registry::CPU_KERNELS;
pub(crate) use registry::execution_kernel;

pub(crate) mod buffer;
mod device;
pub(crate) mod dispatch;
mod dtype;
pub(crate) mod kernels;
mod storage;

pub use buffer::CPU_STORAGE_ALIGNMENT;
pub use device::CpuDevice;
pub use dtype::CpuElement;
pub(crate) use dtype::IntoCpuStorageBuffer;
pub use kernels::utils::{BinaryElement, CmpElement, ReduceElement, UnaryElement};
pub(crate) use storage::{CpuInput, CpuOutput};
pub use storage::{CpuStorage, CpuStorageMutRef, CpuStorageRef};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendDevice;
    use crate::{DType, Shape};

    fn assert_aligned(storage: &CpuStorage) {
        match storage {
            CpuStorage::U8(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
            CpuStorage::U32(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
            CpuStorage::I16(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
            CpuStorage::I32(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
            CpuStorage::I64(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
            CpuStorage::BF16(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
            CpuStorage::F16(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
            CpuStorage::F32(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
            CpuStorage::F64(data) => assert!(data.is_aligned_to(CPU_STORAGE_ALIGNMENT)),
        }
    }

    #[test]
    fn all_owned_cpu_storage_variants_are_aligned() {
        let device = CpuDevice;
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
            assert_aligned(&device.zeros(&Shape::from(17), dtype).unwrap());
        }
    }
}
