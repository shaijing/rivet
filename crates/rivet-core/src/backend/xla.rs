//! PJRT owns the physical layout. Rivet strides address the logical row-major
//! sequence returned by a host transfer, never a device pointer.
use super::native::CpuElement;
use crate::{
    CpuStorage, CpuStorageRef, DType, Device, DeviceLocation, Error, LayoutRef, Result, Storage,
    Tensor,
};
use half::{bf16, f16};
use rivet_pjrt::{BufferSpec, PjrtBuffer, PjrtClient, PjrtDType, PjrtDevice};

macro_rules! buffer_types {
    ($($ty:ident: $variant:ident),+ $(,)?) => {
        impl From<DType> for PjrtDType {
            fn from(dtype: DType) -> Self {
                match dtype { $(DType::$variant => Self::$variant,)+ }
            }
        }
        impl From<PjrtDType> for DType {
            fn from(dtype: PjrtDType) -> Self {
                match dtype { $(PjrtDType::$variant => Self::$variant,)+ }
            }
        }

        fn bytes(storage: CpuStorageRef<'_>) -> &[u8] {
            match storage { $(CpuStorageRef::$variant(v) => bytemuck::cast_slice(v),)+ }
        }

        fn decode(buffer: &PjrtBuffer) -> Result<CpuStorage> {
            let data = buffer.to_bytes().map_err(Error::Pjrt)?;
            let dtype = buffer.spec().dtype;
            let chunks = data.chunks_exact(dtype.size_in_bytes());
            match dtype {
                $(PjrtDType::$variant => <$ty>::into_cpu_storage_iter(
                    chunks.map(|v| <$ty>::from_ne_bytes(v.try_into().expect("dtype width")))
                ),)+
            }
        }
    }
}
crate::tensor::for_each_dtype!(@list buffer_types);

impl From<PjrtDevice> for Device {
    fn from(device: PjrtDevice) -> Self {
        match device {
            PjrtDevice::Cpu => Self::xla_cpu(),
            PjrtDevice::Cuda(i) => Self::xla_cuda(i),
        }
    }
}

fn client(location: DeviceLocation) -> Result<PjrtClient> {
    Ok(match location {
        DeviceLocation::Cpu => PjrtClient::cpu().map_err(Error::Pjrt)?,
        DeviceLocation::Cuda(index) => PjrtClient::cuda(index).map_err(Error::Pjrt)?,
    })
}

/// Immutable PJRT allocation. The handle can be shared across tensors and clients.
pub struct XlaStorage {
    buffer: PjrtBuffer,
    len: usize,
}

impl std::fmt::Debug for XlaStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XlaStorage")
            .field("device", &self.device())
            .field("spec", self.buffer.spec())
            .finish()
    }
}

impl XlaStorage {
    fn wrap(buffer: PjrtBuffer) -> Result<Storage> {
        let len =
            buffer.spec().byte_len().map_err(Error::Pjrt)? / buffer.spec().dtype.size_in_bytes();
        Ok(Storage::Xla(Box::new(Self { buffer, len })))
    }
    pub fn buffer(&self) -> &PjrtBuffer {
        &self.buffer
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn device(&self) -> Device {
        self.buffer.device().into()
    }
    pub(crate) fn dtype(&self) -> DType {
        self.buffer.spec().dtype.into()
    }

    pub(crate) fn upload(
        location: DeviceLocation,
        host: &CpuStorage,
        layout: LayoutRef<'_>,
    ) -> Result<Storage> {
        layout.validate_for_storage(host.len())?;
        let packed;
        let data = if let Some((start, end)) = layout.contiguous_offsets() {
            let width = host.dtype().size_in_bytes();
            bytes(host.as_ref())
                .get(start * width..end * width)
                .ok_or(Error::StorageOutOfBounds)?
        } else {
            packed = host.copy_logical(layout)?;
            bytes(packed.as_ref())
        };
        let spec = BufferSpec {
            dims: layout.dims().to_vec(),
            dtype: host.dtype().into(),
        };
        Self::wrap(
            client(location)?
                .put_bytes(data, spec)
                .map_err(Error::Pjrt)?,
        )
    }

    pub(crate) fn download(&self, layout: LayoutRef<'_>) -> Result<Storage> {
        layout.validate_for_storage(self.len)?;
        let host = decode(&self.buffer)?;
        let host = if layout.contiguous_offsets() == Some((0, self.len)) {
            host
        } else {
            host.copy_logical(layout)?
        };
        Ok(Storage::Cpu(host))
    }

    pub(crate) fn copy_all(&self, layout: LayoutRef<'_>) -> Result<Storage> {
        layout.validate_for_storage(self.len)?;
        let bytes = self.buffer.to_bytes().map_err(Error::Pjrt)?;
        Self::wrap(
            client(self.device().location())?
                .put_bytes(&bytes, self.buffer.spec().clone())
                .map_err(Error::Pjrt)?,
        )
    }
}

impl Tensor {
    /// Share a PJRT allocation without downloading it.
    pub fn from_pjrt_buffer(buffer: PjrtBuffer) -> Result<Self> {
        let shape = buffer.spec().dims.clone().into();
        Self::from_exact_owned_storage(XlaStorage::wrap(buffer)?, shape)
    }

    /// Borrow a complete, shape-matched buffer. Explicitly materialize views
    /// with force_contiguous before handing them to a PJRT executable.
    pub fn pjrt_buffer(&self) -> Result<&PjrtBuffer> {
        self.require_concrete()?;
        let Storage::Xla(x) = self.storage()? else {
            return Err(Error::DeviceMismatch);
        };
        if self.dims() != x.buffer.spec().dims
            || self.layout()?.contiguous_offsets() != Some((0, x.len))
        {
            return Err(Error::UnsupportedBackendOperation {
                op: "PJRT view input (call force_contiguous first)",
            });
        }
        Ok(&x.buffer)
    }
}
