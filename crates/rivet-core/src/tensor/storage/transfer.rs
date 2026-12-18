use crate::{Device, backend::BackendStorage};
use crate::{LayoutRef, Result, Storage};

impl Storage {
    /// Copies a logical view to a target device as a new contiguous storage.
    pub(crate) fn to_device(&self, layout: LayoutRef<'_>, device: &Device) -> Result<Self> {
        // Explicit pairs force each new cross-backend route to choose a
        // transport or return UnsupportedBackendOperation.
        match (self, device) {
            #[cfg(feature = "cuda")]
            (Self::Cpu(_), Device::Cuda(index)) => {
                crate::backend::cuda::upload(*index, self, layout)
            }
            #[cfg(feature = "cuda")]
            (Self::Cuda(gpu), Device::Cpu) => gpu.download(layout),
            #[cfg(feature = "cuda")]
            (Self::Cuda(gpu), Device::Cuda(index)) => Ok(gpu
                .copy_to(layout, &crate::CudaDevice::new(*index))?
                .storage()),
            (Self::Cpu(storage), Device::Cpu) => {
                Ok(Self::Cpu(storage.copy_to(layout, &crate::CpuDevice)?))
            }
        }
    }
}
