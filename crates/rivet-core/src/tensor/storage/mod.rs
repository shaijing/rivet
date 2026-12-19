mod transfer;
pub use crate::backend::xla::PjrtStorage;
use crate::host_kernels::CloneHost;
use crate::{DType, LayoutRef, Result, TensorElement};
use rivet_host::HostStorage;
impl PjrtStorage {
    pub(super) fn base_ptr(&self) -> *const u8 {
        self.host().map_or(std::ptr::null(), HostStorage::base_ptr)
    }
    pub(super) fn base_alignment(&self) -> usize {
        self.host().map_or(1, HostStorage::base_alignment)
    }
    pub(super) fn effective_alignment(&self, layout: LayoutRef<'_>) -> Result<usize> {
        if self.device().is_cpu() {
            self.host()?.effective_alignment(layout)
        } else {
            Ok(1)
        }
    }
    pub(crate) fn as_slice<T: TensorElement>(&self) -> Result<&[T]> {
        T::host_storage_as_slice(self.host()?)
    }
    pub(crate) fn as_mut_slice<T: TensorElement>(&mut self) -> Result<&mut [T]> {
        T::host_storage_as_mut_slice(self.host_mut()?)
    }
    pub fn can_transfer_exclusively(&self) -> bool {
        self.device().is_cpu()
    }
    pub fn same_device(&self, rhs: &Self) -> bool {
        self.device() == rhs.device()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn try_clone(&self, layout: LayoutRef<'_>) -> Result<Self> {
        if self.device().is_cpu() {
            Ok(Self::from_host(self.host()?.try_clone(layout)?))
        } else {
            self.copy_all(layout)
        }
    }
    pub fn to_dtype(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self> {
        if self.device().is_cpu() {
            Ok(Self::from_host(self.host()?.to_dtype(layout, dtype)?))
        } else {
            self.copy_view(layout, dtype)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Shape};

    #[test]
    fn host_storage_metadata_matches_the_logical_device() {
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
            let storage =
                PjrtStorage::from_host(crate::host_kernels::zeros(&shape, dtype).unwrap());
            assert_eq!(storage.dtype(), dtype);
            assert!(storage.device().same_device(&Device::Cpu));
            assert!(storage.same_device(&storage));
        }
    }
}
