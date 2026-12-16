use super::buffer::{AlignedBuffer, AlignedBufferBuilder};
use super::storage::CpuStorage;
use crate::backend::BackendDevice;
use crate::{DType, OpId, Result, Shape};
use half::{bf16, f16};

use crate::backend::native::dispatch::stateful;

cpu_kernels! { KERNELS;
    ALL => [
        Full: Factory(stateful::Full),
        Arange: Factory(stateful::Arange),
        FullLike: Factory(stateful::FullLike),
        Eye: Factory(stateful::Eye),
        Linspace: Factory(stateful::Linspace),
        RandPerm: Factory(stateful::RandPerm), Multinomial, TrilMask: Factory(stateful::TrilMask),
        TriuMask: Factory(stateful::TriuMask),
        Zeros: Factory(stateful::Zeros),
        Ones: Factory(stateful::Ones),
        ZerosLike: Factory(stateful::ZerosLike),
        OnesLike: Factory(stateful::OnesLike),
        ArangeStep: Factory(stateful::ArangeStep),
    ],
    INTEGERS => [
        RandInt: Factory(stateful::RandInt),
    ],
    FLOATS => [
        Rand: Factory(stateful::Rand),
        Randn: Factory(stateful::Randn),
        RandLike: Factory(stateful::RandLike),
        RandnLike: Factory(stateful::RandnLike),
        Logspace: Factory(stateful::Logspace),
    ],
}

#[derive(Clone, Debug, Default)]
pub struct CpuDevice;

fn filled<T: Copy>(value: T, count: usize) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(count)?;
    builder.extend_repeated(value, count)?;
    builder.finish()
}

impl BackendDevice for CpuDevice {
    type Storage = CpuStorage;

    fn kernel(&self, op: OpId) -> Option<&'static crate::backend::KernelDef> {
        super::CPU_KERNELS[op as usize].as_ref()
    }

    fn supported_dtypes(&self, op: OpId) -> &'static [DType] {
        super::registry::supported_dtypes(op)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let count = shape.checked_elem_count()?;
        Ok(match dtype {
            DType::U8 => CpuStorage::U8(filled(0, count)?),
            DType::U32 => CpuStorage::U32(filled(0, count)?),
            DType::I16 => CpuStorage::I16(filled(0, count)?),
            DType::I32 => CpuStorage::I32(filled(0, count)?),
            DType::I64 => CpuStorage::I64(filled(0, count)?),
            DType::BF16 => CpuStorage::BF16(filled(bf16::from_f32(0.0), count)?),
            DType::F16 => CpuStorage::F16(filled(f16::from_f32(0.0), count)?),
            DType::F32 => CpuStorage::F32(filled(0.0, count)?),
            DType::F64 => CpuStorage::F64(filled(0.0, count)?),
        })
    }

    fn ones(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let count = shape.checked_elem_count()?;
        Ok(match dtype {
            DType::U8 => CpuStorage::U8(filled(1, count)?),
            DType::U32 => CpuStorage::U32(filled(1, count)?),
            DType::I16 => CpuStorage::I16(filled(1, count)?),
            DType::I32 => CpuStorage::I32(filled(1, count)?),
            DType::I64 => CpuStorage::I64(filled(1, count)?),
            DType::BF16 => CpuStorage::BF16(filled(bf16::from_f32(1.0), count)?),
            DType::F16 => CpuStorage::F16(filled(f16::from_f32(1.0), count)?),
            DType::F32 => CpuStorage::F32(filled(1.0, count)?),
            DType::F64 => CpuStorage::F64(filled(1.0, count)?),
        })
    }

    fn storage_from_vec<T: crate::backend::native::CpuElement>(
        &self,
        data: Vec<T>,
    ) -> Result<Self::Storage> {
        T::into_cpu_storage(data)
    }

    fn storage_from_slice<T: crate::backend::native::CpuElement>(
        &self,
        data: &[T],
    ) -> Result<Self::Storage> {
        T::into_cpu_storage(data.to_vec())
    }
}
