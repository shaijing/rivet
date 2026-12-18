use crate::{
    Device,
    backend::{BackendStorage, EagerDevice},
};
use crate::{LayoutRef, Result, Storage};

impl Storage {
    /// Copies a logical view to a target device as a new contiguous storage.
    pub(crate) fn to_device(&self, layout: LayoutRef<'_>, device: &Device) -> Result<Self> {
        // Explicit pairs force each new cross-backend route to choose a
        // transport or return UnsupportedBackendOperation.
        #[cfg(feature = "xla")]
        if let Device::Xla(location) = device {
            use crate::backend::xla::XlaStorage;
            if let Self::Xla(x) = self
                && x.device() == *device
            {
                return x.copy_view(layout, x.dtype());
            }
            if let Self::Cpu(cpu) = self {
                return XlaStorage::upload(*location, cpu, layout);
            }
            let Self::Cpu(cpu) = self.to_device(layout, &Device::Cpu)? else {
                return Err(crate::Error::DeviceMismatch);
            };
            let dense = crate::Layout::contiguous(layout.dims());
            return XlaStorage::upload(*location, &cpu, dense.as_ref());
        }
        match (self, device.eager()?) {
            #[cfg(feature = "xla")]
            (Self::Xla(x), EagerDevice::Cpu) => x.download(layout),
            #[cfg(all(feature = "xla", feature = "cuda"))]
            (Self::Xla(x), EagerDevice::Cuda(index)) => {
                let Self::Cpu(cpu) = x.download(layout)? else {
                    return Err(crate::Error::DeviceMismatch);
                };
                crate::backend::cuda::from_host(index, cpu)
            }
            #[cfg(feature = "cuda")]
            (Self::Cpu(_), EagerDevice::Cuda(index)) => {
                crate::backend::cuda::upload(index, self, layout)
            }
            #[cfg(feature = "cuda")]
            (Self::Cuda(gpu), EagerDevice::Cpu) => gpu.download(layout),
            #[cfg(feature = "cuda")]
            (Self::Cuda(gpu), EagerDevice::Cuda(index)) => Ok(gpu
                .copy_to(layout, &crate::CudaDevice::new(index))?
                .storage()),
            (Self::Cpu(storage), EagerDevice::Cpu) => {
                Ok(Self::Cpu(storage.copy_to(layout, &crate::CpuDevice)?))
            }
        }
    }
}
