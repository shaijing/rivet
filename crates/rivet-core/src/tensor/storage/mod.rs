mod transfer;
use crate::backend::xla::{cpu_client, pjrt_dtype, tensor_dtype};
use crate::{DType, Device, Error, LayoutRef, Result, TensorElement};
use rivet_host::{BufferView, HostBuffer};
use rivet_pjrt::{BufferSpec, PjrtBuffer};
use std::sync::{Arc, Weak};

/// A concrete allocation has exactly one owner model, independent of tensor views.
pub enum Storage {
    Host(HostBuffer),
    Pjrt(DeviceAllocation),
}

/// The source, when present, is the Host storage backing this exact CPU
/// view. Only the PJRT release callback needs to keep it alive.
pub struct DeviceAllocation {
    buffer: PjrtBuffer,
    source: Weak<Storage>,
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage")
            .field("device", &self.device())
            .field("len", &self.len())
            .field("dtype", &self.dtype())
            .finish()
    }
}
impl Storage {
    pub fn from_host(host: HostBuffer) -> Self {
        Self::Host(host)
    }
    pub(crate) fn from_device_buffer(buffer: PjrtBuffer) -> Result<Self> {
        buffer.spec().byte_len().map_err(Error::Pjrt)?;
        Ok(Self::Pjrt(DeviceAllocation {
            buffer,
            source: Weak::new(),
        }))
    }

    pub(crate) fn import_cpu(data: Arc<Self>, dims: &[usize]) -> Result<Self> {
        // PJRT uses signed dimensions. An empty logical view can have
        // inactive dimensions outside that range, so retain its shape in Layout.
        let physical = if data.is_empty()
            && dims
                .iter()
                .try_fold(data.dtype().size_in_bytes() as i64, |size, &d| {
                    size.checked_mul(i64::try_from(d.max(1)).ok()?)
                })
                .is_none()
        {
            vec![0]
        } else {
            dims.to_vec()
        };
        let spec = BufferSpec {
            dims: physical,
            dtype: pjrt_dtype(data.dtype()),
        };
        if !matches!(&*data, Self::Host(_)) {
            return Err(Error::UnsupportedBackendOperation {
                op: "CPU import requires Host storage",
            });
        }
        let source = Arc::downgrade(&data);
        let buffer = cpu_client()
            .map_err(Error::Pjrt)?
            .import_external_buffer(
                data,
                |storage| {
                    let Self::Host(host) = storage else {
                        unreachable!()
                    };
                    host.view().bytes()
                },
                spec,
            )
            .map_err(Error::Pjrt)?;
        Ok(Self::Pjrt(DeviceAllocation { buffer, source }))
    }

    pub(crate) fn resident(&self) -> Option<&PjrtBuffer> {
        match self {
            Self::Host(_) => None,
            Self::Pjrt(device) => Some(&device.buffer),
        }
    }
    pub fn device(&self) -> Device {
        match self {
            Self::Host(_) => Device::Host,
            Self::Pjrt(device) => device.buffer.device().into(),
        }
    }
    pub fn dtype(&self) -> DType {
        match self {
            Self::Host(b) => b.dtype(),
            Self::Pjrt(device) => tensor_dtype(device.buffer.spec().dtype),
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Host(b) => b.len(),
            Self::Pjrt(device) => {
                device.buffer.spec().byte_len().expect("verified PJRT spec")
                    / self.dtype().size_in_bytes()
            }
        }
    }
    pub(crate) fn has_aliases(&self) -> bool {
        matches!(self, Self::Pjrt(device) if !device.buffer.is_unique() || device.source.strong_count() > 1)
    }
    pub(crate) fn allocation(self: &Arc<Self>) -> Option<Arc<Self>> {
        match self.as_ref() {
            Self::Host(_) => Some(Arc::clone(self)),
            Self::Pjrt(device) => device.source.upgrade(),
        }
    }
    pub(crate) fn view(&self) -> Result<BufferView<'_>> {
        match self {
            Self::Host(b) => Ok(b.view()),
            Self::Pjrt(device) if self.device().is_cpu() => Ok(BufferView::from_bytes(
                device.buffer.cpu_bytes().map_err(Error::Pjrt)?,
                self.dtype(),
            )?),
            _ => Err(Error::UnsupportedBackendOperation { op: "CPU slice" }),
        }
    }
    pub(super) fn base_ptr(&self) -> *const u8 {
        self.view().map_or(std::ptr::null(), |v| v.bytes().as_ptr())
    }
    pub(super) fn base_alignment(&self) -> usize {
        if !self.device().is_host_accessible() {
            return 1;
        }
        if self.is_empty() {
            return crate::HOST_STORAGE_ALIGNMENT;
        }
        let addr = self.base_ptr().addr();
        if addr == 0 {
            1
        } else {
            crate::HOST_STORAGE_ALIGNMENT.min(1usize << addr.trailing_zeros())
        }
    }
    pub(super) fn effective_alignment(&self, layout: LayoutRef<'_>) -> Result<usize> {
        layout.validate_for_storage(self.len())?;
        let offset = layout
            .start_offset()
            .checked_mul(self.dtype().size_in_bytes())
            .ok_or(Error::StorageOutOfBounds)?;
        if offset == 0 || layout.elem_count() == 0 {
            return Ok(self.base_alignment());
        }
        Ok(self.base_alignment().min(1usize << offset.trailing_zeros()))
    }
    pub(crate) fn as_slice<T: TensorElement>(&self) -> Result<&[T]> {
        Ok(self.view()?.as_slice()?)
    }
    pub(crate) fn as_mut_slice<T: TensorElement>(&mut self) -> Result<&mut [T]> {
        let Self::Host(data) = self else {
            return Err(Error::UnsupportedBackendOperation {
                op: "mutable PJRT storage",
            });
        };
        Ok(data.as_mut_slice()?)
    }

    // TensorRepr already unwrapped the sole Arc<Storage>. For a CPU import,
    // release PJRT before testing whether the original allocation is unique.
    pub(crate) fn writable(self) -> std::result::Result<Self, Self> {
        let Self::Pjrt(device) = &self else {
            return Ok(self);
        };
        if let Some(owner) = device.source.upgrade() {
            drop(self);
            return Ok(Arc::try_unwrap(owner).unwrap_or_else(|shared| {
                let Self::Host(data) = shared.as_ref() else {
                    unreachable!()
                };
                Self::Host(data.clone())
            }));
        }
        match self
            .view()
            .and_then(|v| Ok(HostBuffer::from_bytes(v.bytes(), v.dtype())?))
        {
            Ok(data) => Ok(Self::Host(data)),
            Err(_) => Err(self),
        }
    }
    pub fn can_transfer_exclusively(&self) -> bool {
        self.device().is_host_accessible()
    }
    pub fn same_device(&self, rhs: &Self) -> bool {
        self.device() == rhs.device()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn try_clone(&self, layout: LayoutRef<'_>) -> Result<Self> {
        if let Self::Host(host) = self {
            Ok(Self::from_host(host.try_clone(layout)?))
        } else {
            self.copy_all(layout)
        }
    }
    pub fn to_dtype(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self> {
        if let Self::Host(host) = self {
            Ok(Self::from_host(host.to_dtype(layout, dtype)?))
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
            let storage = Storage::from_host(rivet_host::zeros(shape.dims(), dtype).unwrap());
            assert_eq!(storage.dtype(), dtype);
            assert!(storage.device().same_device(&Device::Host));
            assert!(storage.same_device(&storage));
        }
    }
}
