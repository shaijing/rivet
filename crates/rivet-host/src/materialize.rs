use half::{bf16, f16};

use crate::{
    AlignedBufferBuilder, DType, Error, HostBuffer, Result, StridedLayoutRef as LayoutRef,
};

impl HostBuffer {
    pub fn try_clone<'a>(&self, layout: impl Into<LayoutRef<'a>>) -> Result<Self> {
        let layout = layout.into();
        layout.validate_for_storage(self.len())?;
        Self::from_bytes(self.view().bytes(), self.dtype())
    }
}

impl crate::HostLayout for LayoutRef<'_> {
    type Error = Error;

    fn byte_offset(self, storage: &HostBuffer) -> Result<usize> {
        self.validate_for_storage(storage.len())?;
        if self.checked_elem_count()? == 0 {
            return Ok(0);
        }
        self.start_offset()
            .checked_mul(storage.dtype().size_in_bytes())
            .ok_or(Error::StorageOutOfBounds)
    }

    /// Materializes a logical layout into a new contiguous storage.
    fn materialize(self, storage: &HostBuffer, dtype: DType) -> Result<HostBuffer> {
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
                Ok(HostBuffer::from(builder.finish()?))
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
fn value_at(storage: &HostBuffer, index: usize) -> Result<HostValue> {
    let value = match storage.dtype() {
        DType::U8 => HostValue::U8(
            *storage
                .as_slice::<u8>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
        DType::U32 => HostValue::U32(
            *storage
                .as_slice::<u32>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
        DType::I16 => HostValue::I16(
            *storage
                .as_slice::<i16>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
        DType::I32 => HostValue::I32(
            *storage
                .as_slice::<i32>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
        DType::I64 => HostValue::I64(
            *storage
                .as_slice::<i64>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
        DType::BF16 => HostValue::BF16(
            *storage
                .as_slice::<half::bf16>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
        DType::F16 => HostValue::F16(
            *storage
                .as_slice::<half::f16>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
        DType::F32 => HostValue::F32(
            *storage
                .as_slice::<f32>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
        DType::F64 => HostValue::F64(
            *storage
                .as_slice::<f64>()?
                .get(index)
                .ok_or(Error::StorageOutOfBounds)?,
        ),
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
