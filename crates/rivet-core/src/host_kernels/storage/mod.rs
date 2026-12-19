//! Layout operations on typed host storage.
mod buffer;
pub(super) mod copy;
pub(crate) use buffer::{AlignedBuffer, AlignedBufferBuilder};
pub(super) use buffer::{aligned_one, aligned_try_iter};
use copy::CopyLogical;
pub(super) use copy::{checked_slice, copy_logical};
mod dtype;
pub use buffer::HOST_STORAGE_ALIGNMENT;
pub use dtype::HostElement;
pub(crate) use dtype::IntoHostStorageBuffer;

use crate::{DType, Error, LayoutRef, Result};
use half::{bf16, f16};

pub(crate) trait IntoAlignedBuffer<T> {
    fn into_aligned(self) -> Result<AlignedBuffer<T>>;
}

impl<T: Copy> IntoAlignedBuffer<T> for Vec<T> {
    fn into_aligned(self) -> Result<AlignedBuffer<T>> {
        AlignedBuffer::from_vec(self).map_err(Into::into)
    }
}

impl<T> IntoAlignedBuffer<T> for AlignedBuffer<T> {
    fn into_aligned(self) -> Result<AlignedBuffer<T>> {
        Ok(self)
    }
}

pub(crate) fn aligned<T, V: IntoAlignedBuffer<T>>(values: V) -> Result<AlignedBuffer<T>> {
    values.into_aligned()
}

pub use rivet_host::{HostStorage, HostStorageMutRef, HostStorageRef};

pub(crate) trait CloneHost: Sized {
    fn try_clone(&self, layout: LayoutRef<'_>) -> Result<Self>;
}
impl CloneHost for HostStorage {
    fn try_clone(&self, layout: LayoutRef<'_>) -> Result<Self> {
        layout.validate_for_storage(self.len())?;
        Ok(match self {
            Self::U8(v) => Self::U8(v.try_clone()?),
            Self::U32(v) => Self::U32(v.try_clone()?),
            Self::I16(v) => Self::I16(v.try_clone()?),
            Self::I32(v) => Self::I32(v.try_clone()?),
            Self::I64(v) => Self::I64(v.try_clone()?),
            Self::BF16(v) => Self::BF16(v.try_clone()?),
            Self::F16(v) => Self::F16(v.try_clone()?),
            Self::F32(v) => Self::F32(v.try_clone()?),
            Self::F64(v) => Self::F64(v.try_clone()?),
        })
    }
}

impl rivet_host::HostLayout for LayoutRef<'_> {
    type Error = Error;

    fn byte_offset(self, storage: &HostStorage) -> Result<usize> {
        self.validate_for_storage(storage.len())?;
        if self.checked_elem_count()? == 0 {
            return Ok(0);
        }
        self.start_offset()
            .checked_mul(storage.dtype().size_in_bytes())
            .ok_or(Error::StorageOutOfBounds)
    }

    /// Materializes a logical layout into a new contiguous storage.
    fn materialize(self, storage: &HostStorage, dtype: DType) -> Result<HostStorage> {
        if dtype == storage.dtype() {
            return storage.copy_logical(self);
        }
        self.validate_for_storage(storage.len())?;
        macro_rules! convert {
            ($variant:ident, $ty:ty, $convert:expr) => {{
                let mut builder = AlignedBufferBuilder::new(self.checked_elem_count()?)?;
                for index in self.strided_index() {
                    builder.write_next($convert(value_at(storage, index)?.to_f64()))?;
                }
                Ok(HostStorage::$variant(builder.finish()?))
            }};
        }

        match dtype {
            DType::U8 => convert!(U8, u8, |value: f64| value as u8),
            DType::U32 => convert!(U32, u32, |value: f64| value as u32),
            DType::I16 => convert!(I16, i16, |value: f64| value as i16),
            DType::I32 => convert!(I32, i32, |value: f64| value as i32),
            DType::I64 => convert!(I64, i64, |value: f64| value as i64),
            DType::BF16 => convert!(BF16, bf16, bf16::from_f64),
            DType::F16 => convert!(F16, f16, f16::from_f64),
            DType::F32 => convert!(F32, f32, |value: f64| value as f32),
            DType::F64 => convert!(F64, f64, |value: f64| value),
        }
    }
}
fn value_at(storage: &HostStorage, index: usize) -> Result<HostValue> {
    let value = match storage {
        HostStorage::U8(data) => HostValue::U8(*data.get(index).ok_or(Error::StorageOutOfBounds)?),
        HostStorage::U32(data) => {
            HostValue::U32(*data.get(index).ok_or(Error::StorageOutOfBounds)?)
        }
        HostStorage::I16(data) => {
            HostValue::I16(*data.get(index).ok_or(Error::StorageOutOfBounds)?)
        }
        HostStorage::I32(data) => {
            HostValue::I32(*data.get(index).ok_or(Error::StorageOutOfBounds)?)
        }
        HostStorage::I64(data) => {
            HostValue::I64(*data.get(index).ok_or(Error::StorageOutOfBounds)?)
        }
        HostStorage::BF16(data) => {
            HostValue::BF16(*data.get(index).ok_or(Error::StorageOutOfBounds)?)
        }
        HostStorage::F16(data) => {
            HostValue::F16(*data.get(index).ok_or(Error::StorageOutOfBounds)?)
        }
        HostStorage::F32(data) => {
            HostValue::F32(*data.get(index).ok_or(Error::StorageOutOfBounds)?)
        }
        HostStorage::F64(data) => {
            HostValue::F64(*data.get(index).ok_or(Error::StorageOutOfBounds)?)
        }
    };
    Ok(value)
}

#[derive(Clone, Copy)]
pub(crate) enum HostValue {
    U8(u8),
    U32(u32),
    I16(i16),
    I32(i32),
    I64(i64),
    BF16(bf16),
    F16(f16),
    F32(f32),
    F64(f64),
}

impl HostValue {
    fn to_f64(self) -> f64 {
        match self {
            Self::U8(value) => value as f64,
            Self::U32(value) => value as f64,
            Self::I16(value) => value as f64,
            Self::I32(value) => value as f64,
            Self::I64(value) => value as f64,
            Self::BF16(value) => value.to_f64(),
            Self::F16(value) => value.to_f64(),
            Self::F32(value) => value as f64,
            Self::F64(value) => value,
        }
    }
}
