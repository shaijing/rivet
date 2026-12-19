mod transfer;
use crate::{DType, Device, Error, LayoutRef, Result, TensorElement};
use rivet_host::{BufferView, HostBuffer};
use rivet_pjrt::PjrtBuffer;
use std::sync::Arc;

/// A concrete allocation has exactly one owner model, independent of tensor views.
pub enum Storage {
    Host(HostBuffer),
    Pjrt(PjrtBuffer),
}

impl rivet_pjrt::HostAllocation for Storage {
    fn host_allocation(&self) -> Option<&HostBuffer> {
        match self {
            Self::Host(data) => Some(data),
            Self::Pjrt(_) => None,
        }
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
        Self::Host(host)
    }
    pub(crate) fn resident(&self) -> Option<&PjrtBuffer> {
        match self {
            Self::Host(_) => None,
            Self::Pjrt(b) => Some(b),
        }
    }
    pub fn device(&self) -> Device {
        match self {
            Self::Host(_) => Device::Host,
            Self::Pjrt(b) => b.device().into(),
        }
    }
    pub fn dtype(&self) -> DType {
        match self {
            Self::Host(b) => b.dtype(),
            Self::Pjrt(b) => b.spec().dtype.into(),
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Host(b) => b.len(),
            Self::Pjrt(b) => {
                b.spec().byte_len().expect("verified PJRT spec") / self.dtype().size_in_bytes()
            }
        }
    }
    pub(crate) fn allocation(self: &Arc<Self>) -> Option<Arc<Self>> {
        match self.as_ref() {
            Self::Host(_) => Some(Arc::clone(self)),
            Self::Pjrt(b) => b.imported_owner(),
        }
    }
    pub(crate) fn view(&self) -> Result<BufferView<'_>> {
        match self {
            Self::Host(b) => Ok(b.view()),
            Self::Pjrt(b) if self.device().is_cpu() => Ok(BufferView::from_bytes(
                b.cpu_bytes().map_err(Error::Pjrt)?,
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
        let Self::Pjrt(buffer) = &self else {
            return Ok(self);
        };
        if let Some(owner) = buffer.imported_owner::<Self>() {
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
        } else if let Some(source) = self.resident().and_then(|b| b.imported_owner::<Self>()) {
            // Preserve alignment and exclusive ownership across a data conversion.
            Self::import_cpu(Arc::new(source.to_dtype(layout, dtype)?), layout.dims())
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
