use crate::{AlignedBuffer, AlignedBufferBuilder, DType, HostStorage, Result};

use half::{bf16, f16};

fn filled<T: Copy>(value: T, count: usize) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(count)?;
    builder.extend_repeated(value, count)?;
    builder.finish()
}

pub fn zeros(shape: &[usize], dtype: DType) -> Result<HostStorage> {
    let count = crate::checked_element_count(shape)?;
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

pub fn ones(shape: &[usize], dtype: DType) -> Result<HostStorage> {
    let count = crate::checked_element_count(shape)?;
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
