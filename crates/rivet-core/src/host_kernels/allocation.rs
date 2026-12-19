use super::storage::HostStorage;
use super::{AlignedBuffer, AlignedBufferBuilder};
use crate::{DType, Result, Shape};
use half::{bf16, f16};

fn filled<T: Copy>(value: T, count: usize) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(count)?;
    builder.extend_repeated(value, count)?;
    builder.finish().map_err(Into::into)
}

pub(crate) fn zeros(shape: &Shape, dtype: DType) -> Result<HostStorage> {
    let count = shape.checked_elem_count()?;
    Ok(match dtype {
        DType::U8 => HostStorage::U8(filled(0, count)?),
        DType::U32 => HostStorage::U32(filled(0, count)?),
        DType::I16 => HostStorage::I16(filled(0, count)?),
        DType::I32 => HostStorage::I32(filled(0, count)?),
        DType::I64 => HostStorage::I64(filled(0, count)?),
        DType::BF16 => HostStorage::BF16(filled(bf16::from_f32(0.0), count)?),
        DType::F16 => HostStorage::F16(filled(f16::from_f32(0.0), count)?),
        DType::F32 => HostStorage::F32(filled(0.0, count)?),
        DType::F64 => HostStorage::F64(filled(0.0, count)?),
    })
}

pub(crate) fn ones(shape: &Shape, dtype: DType) -> Result<HostStorage> {
    let count = shape.checked_elem_count()?;
    Ok(match dtype {
        DType::U8 => HostStorage::U8(filled(1, count)?),
        DType::U32 => HostStorage::U32(filled(1, count)?),
        DType::I16 => HostStorage::I16(filled(1, count)?),
        DType::I32 => HostStorage::I32(filled(1, count)?),
        DType::I64 => HostStorage::I64(filled(1, count)?),
        DType::BF16 => HostStorage::BF16(filled(bf16::from_f32(1.0), count)?),
        DType::F16 => HostStorage::F16(filled(f16::from_f32(1.0), count)?),
        DType::F32 => HostStorage::F32(filled(1.0, count)?),
        DType::F64 => HostStorage::F64(filled(1.0, count)?),
    })
}
