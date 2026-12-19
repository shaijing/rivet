use std::sync::{Arc, Weak};

use rivet_host::{BufferView, HostBuffer};
use rivet_pjrt::{BufferSpec, PjrtBuffer, PjrtView, WeakPjrtView};

use crate::backend::xla::{cpu_client, pjrt_dtype, tensor_dtype};
use crate::{DType, Device, Error, LayoutRef, Result, TensorElement};

mod transfer;
/// A concrete allocation has exactly one owner model, independent of tensor views.
#[derive(Clone)]
pub enum Storage {
    Host(Arc<HostBuffer>),
    Pjrt(DeviceAllocation),
}

/// The source, when present, is the Host storage backing this exact CPU
/// view. Only the PJRT release callback needs to keep it alive.
#[derive(Clone)]
pub struct DeviceAllocation {
    view: PjrtView,
    source: Weak<HostBuffer>,
}

/// Non-owning reference to a concrete storage allocation.
#[derive(Clone, Default)]
pub struct WeakStorage(WeakAllocation);

#[derive(Clone, Default)]
enum WeakAllocation {
    #[default]
    Empty,
    Host(Weak<HostBuffer>),
    Pjrt(WeakPjrtView, Weak<HostBuffer>),
}

impl WeakStorage {
    pub fn upgrade(&self) -> Option<Storage> {
        match &self.0 {
            WeakAllocation::Empty => None,
            WeakAllocation::Host(data) => Some(Storage::Host(data.upgrade()?)),
            WeakAllocation::Pjrt(view, source) => Some(Storage::Pjrt(DeviceAllocation {
                view: view.upgrade()?,
                source: source.clone(),
            })),
        }
    }
    pub fn strong_count(&self) -> usize {
        match &self.0 {
            WeakAllocation::Empty => 0,
            WeakAllocation::Host(data) => data.strong_count(),
            WeakAllocation::Pjrt(view, _) => view.strong_count(),
        }
    }
    /// Opaque allocation identity. Never dereference this address.
    pub fn as_ptr(&self) -> *const () {
        match &self.0 {
            WeakAllocation::Empty => std::ptr::null(),
            WeakAllocation::Host(data) => data.as_ptr().cast(),
            WeakAllocation::Pjrt(view, _) => view.as_ptr(),
        }
    }
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.as_ptr() == other.as_ptr()
    }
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
        Self::Host(Arc::new(host))
    }
    pub(crate) fn from_device_buffer(buffer: PjrtBuffer) -> Result<Self> {
        buffer.spec().byte_len().map_err(Error::Pjrt)?;
        Ok(Self::Pjrt(DeviceAllocation {
            view: PjrtView::new(buffer),
            source: Weak::new(),
        }))
    }

    pub(crate) fn import_cpu(data: Arc<HostBuffer>, dims: &[usize]) -> Result<Self> {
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
        let source = Arc::downgrade(&data);
        let buffer = cpu_client()
            .map_err(Error::Pjrt)?
            .import_external_buffer(data, |host| host.view().bytes(), spec)
            .map_err(Error::Pjrt)?;
        Ok(Self::Pjrt(DeviceAllocation {
            view: PjrtView::new(buffer),
            source,
        }))
    }

    pub(crate) fn downgrade(&self) -> WeakStorage {
        WeakStorage(match self {
            Self::Host(data) => WeakAllocation::Host(Arc::downgrade(data)),
            Self::Pjrt(device) => {
                WeakAllocation::Pjrt(device.view.downgrade(), device.source.clone())
            }
        })
    }

    pub(crate) fn resident(&self) -> Option<&PjrtBuffer> {
        match self {
            Self::Host(_) => None,
            Self::Pjrt(device) => Some(device.view.buffer()),
        }
    }
    pub fn device(&self) -> Device {
        match self {
            Self::Host(_) => Device::Host,
            Self::Pjrt(device) => device.view.buffer().device().into(),
        }
    }
    pub fn dtype(&self) -> DType {
        match self {
            Self::Host(b) => b.dtype(),
            Self::Pjrt(device) => tensor_dtype(device.view.buffer().spec().dtype),
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Host(b) => b.len(),
            Self::Pjrt(device) => {
                device
                    .view
                    .buffer()
                    .spec()
                    .byte_len()
                    .expect("verified PJRT spec")
                    / self.dtype().size_in_bytes()
            }
        }
    }
    pub(crate) fn is_unique(&self) -> bool {
        match self {
            Self::Host(data) => Arc::strong_count(data) == 1,
            Self::Pjrt(device) => {
                device.view.buffer().is_unique() && device.source.strong_count() <= 1
            }
        }
    }
    pub(crate) fn allocation(&self) -> Option<Arc<HostBuffer>> {
        match self {
            Self::Host(data) => Some(Arc::clone(data)),
            Self::Pjrt(device) => device.source.upgrade(),
        }
    }
    pub(crate) fn same_allocation(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Host(a), Self::Host(b)) => Arc::ptr_eq(a, b),
            (Self::Pjrt(a), Self::Pjrt(b)) => {
                a.view.buffer().same_allocation(b.view.buffer())
                    || (a.source.strong_count() != 0 && a.source.ptr_eq(&b.source))
            }
            (Self::Host(data), Self::Pjrt(device)) | (Self::Pjrt(device), Self::Host(data)) => {
                Arc::as_ptr(data) == device.source.as_ptr()
            }
        }
    }
    pub(crate) fn view(&self) -> Result<BufferView<'_>> {
        match self {
            Self::Host(b) => Ok(b.view()),
            Self::Pjrt(device) if self.device().is_cpu() => Ok(BufferView::from_bytes(
                device.view.buffer().cpu_bytes().map_err(Error::Pjrt)?,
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
        Ok(Arc::get_mut(data)
            .expect("exclusive Host storage")
            .as_mut_slice()?)
    }

    pub(crate) fn writable(self) -> std::result::Result<Self, Self> {
        match self {
            Self::Host(mut data) => {
                if Arc::get_mut(&mut data).is_some() {
                    return Ok(Self::Host(data));
                }
                // Revoke outstanding weak references atomically, without
                // moving the aligned payload. A live second owner vetoes it.
                Arc::try_unwrap(data)
                    .map(Self::from_host)
                    .map_err(Self::Host)
            }
            Self::Pjrt(ref device) if !device.view.is_only_view() => Err(self),
            Self::Pjrt(ref device) => {
                if let Some(mut owner) = device.source.upgrade() {
                    drop(self);
                    // Release PJRT first. Only pending reads, exports or
                    // independent Host owners now require a private copy.
                    Arc::make_mut(&mut owner);
                    return Ok(Self::Host(owner));
                }
                match self
                    .view()
                    .and_then(|v| Ok(HostBuffer::from_bytes(v.bytes(), v.dtype())?))
                {
                    Ok(data) => Ok(Self::from_host(data)),
                    Err(_) => Err(self),
                }
            }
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
    /// Copy the backing allocation while preserving the view layout.
    /// Use `clone()` to share the allocation.
    pub fn copy(&self, layout: LayoutRef<'_>) -> Result<Self> {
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
    use crate::tensor::storage::*;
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
