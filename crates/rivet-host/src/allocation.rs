use half::{bf16, f16};

use crate::{AlignedBuffer, AlignedBufferBuilder, DType, HostBuffer, Result};

fn filled<T: Copy>(value: T, count: usize) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(count)?;
    builder.extend_repeated(value, count)?;
    builder.finish()
}

pub fn zeros(shape: &[usize], dtype: DType) -> Result<HostBuffer> {
    let count = crate::checked_element_count(shape)?;
    Ok(match dtype {
        DType::U8 => HostBuffer::from(filled::<u8>(0, count)?),
        DType::U32 => HostBuffer::from(filled::<u32>(0, count)?),
        DType::I16 => HostBuffer::from(filled::<i16>(0, count)?),
        DType::I32 => HostBuffer::from(filled::<i32>(0, count)?),
        DType::I64 => HostBuffer::from(filled::<i64>(0, count)?),
        DType::BF16 => HostBuffer::from(filled::<half::bf16>(bf16::from_f32(0.0), count)?),
        DType::F16 => HostBuffer::from(filled::<half::f16>(f16::from_f32(0.0), count)?),
        DType::F32 => HostBuffer::from(filled::<f32>(0.0, count)?),
        DType::F64 => HostBuffer::from(filled::<f64>(0.0, count)?),
    })
}

pub fn ones(shape: &[usize], dtype: DType) -> Result<HostBuffer> {
    let count = crate::checked_element_count(shape)?;
    Ok(match dtype {
        DType::U8 => HostBuffer::from(filled::<u8>(1, count)?),
        DType::U32 => HostBuffer::from(filled::<u32>(1, count)?),
        DType::I16 => HostBuffer::from(filled::<i16>(1, count)?),
        DType::I32 => HostBuffer::from(filled::<i32>(1, count)?),
        DType::I64 => HostBuffer::from(filled::<i64>(1, count)?),
        DType::BF16 => HostBuffer::from(filled::<half::bf16>(bf16::from_f32(1.0), count)?),
        DType::F16 => HostBuffer::from(filled::<half::f16>(f16::from_f32(1.0), count)?),
        DType::F32 => HostBuffer::from(filled::<f32>(1.0, count)?),
        DType::F64 => HostBuffer::from(filled::<f64>(1.0, count)?),
    })
}
