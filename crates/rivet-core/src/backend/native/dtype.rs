use crate::backend::native::{
    CpuStorage, CpuStorageRef,
    buffer::{AlignedBuffer, AlignedBufferBuilder},
};
use crate::{DType, Error, ExactOutput, Result, WithDType};
use half::{bf16, f16};

/// Typed access to native CPU allocations.
pub trait CpuElement: WithDType {
    fn into_cpu_storage(data: Vec<Self>) -> Result<CpuStorage>;

    fn into_cpu_storage_iter<I>(data: I) -> Result<CpuStorage>
    where
        I: ExactSizeIterator<Item = Self>;

    fn try_into_cpu_storage_iter<I>(data: I) -> Result<CpuStorage>
    where
        I: ExactSizeIterator<Item = Result<Self>>;

    fn into_cpu_storage_with<F>(len: usize, fill: F) -> Result<CpuStorage>
    where
        F: FnOnce(&mut dyn FnMut(Self) -> Result<()>) -> Result<()>,
        Self: Sized;

    fn into_cpu_storage_writer<F>(len: usize, fill: F) -> Result<CpuStorage>
    where
        F: FnOnce(&mut ExactOutput<Self>) -> Result<()>,
        Self: Sized;

    fn cpu_storage_as_slice(storage: &CpuStorage) -> Result<&[Self]>;

    fn cpu_storage_ref_as_slice(storage: CpuStorageRef<'_>) -> Result<&[Self]> {
        Err(Error::UnexpectedDType {
            expected: Self::DTYPE,
            actual: storage.dtype(),
        })
    }

    fn cpu_storage_as_mut_slice(storage: &mut CpuStorage) -> Result<&mut [Self]>;
}

pub(crate) trait IntoCpuStorageBuffer: CpuElement {
    fn into_cpu_storage_buffer(data: AlignedBuffer<Self>) -> CpuStorage;
}

macro_rules! impl_cpu_element {
    ($ty:ty, $variant:ident) => {
        impl CpuElement for $ty {
            fn into_cpu_storage(data: Vec<Self>) -> Result<CpuStorage> {
                AlignedBuffer::from_vec(data).map(CpuStorage::$variant)
            }

            fn into_cpu_storage_iter<I>(data: I) -> Result<CpuStorage>
            where
                I: ExactSizeIterator<Item = Self>,
            {
                let mut builder = AlignedBufferBuilder::new(data.len())?;
                for value in data {
                    builder.write_next(value)?;
                }
                builder.finish().map(CpuStorage::$variant)
            }

            fn try_into_cpu_storage_iter<I>(data: I) -> Result<CpuStorage>
            where
                I: ExactSizeIterator<Item = Result<Self>>,
            {
                let mut builder = AlignedBufferBuilder::new(data.len())?;
                for value in data {
                    builder.write_next(value?)?;
                }
                builder.finish().map(CpuStorage::$variant)
            }

            fn into_cpu_storage_with<F>(len: usize, fill: F) -> Result<CpuStorage>
            where
                F: FnOnce(&mut dyn FnMut(Self) -> Result<()>) -> Result<()>,
            {
                let mut builder = AlignedBufferBuilder::new(len)?;
                let mut write = |value| builder.write_next(value);
                fill(&mut write)?;
                builder.finish().map(CpuStorage::$variant)
            }

            fn into_cpu_storage_writer<F>(len: usize, fill: F) -> Result<CpuStorage>
            where
                F: FnOnce(&mut ExactOutput<Self>) -> Result<()>,
            {
                let mut output = ExactOutput::new(len)?;
                fill(&mut output)?;
                output.finish().map(CpuStorage::$variant)
            }

            fn cpu_storage_as_slice(storage: &CpuStorage) -> Result<&[Self]> {
                match storage {
                    CpuStorage::$variant(data) => Ok(data.as_slice()),
                    _ => Err(Error::UnexpectedDType {
                        expected: DType::$variant,
                        actual: storage.dtype(),
                    }),
                }
            }

            fn cpu_storage_ref_as_slice(storage: CpuStorageRef<'_>) -> Result<&[Self]> {
                match storage {
                    CpuStorageRef::$variant(data) => Ok(data),
                    _ => Err(Error::UnexpectedDType {
                        expected: DType::$variant,
                        actual: storage.dtype(),
                    }),
                }
            }

            fn cpu_storage_as_mut_slice(storage: &mut CpuStorage) -> Result<&mut [Self]> {
                match storage {
                    CpuStorage::$variant(data) => Ok(data.as_mut_slice()),
                    _ => Err(Error::UnexpectedDType {
                        expected: DType::$variant,
                        actual: storage.dtype(),
                    }),
                }
            }
        }

        impl IntoCpuStorageBuffer for $ty {
            fn into_cpu_storage_buffer(data: AlignedBuffer<Self>) -> CpuStorage {
                CpuStorage::$variant(data)
            }
        }
    };
}

crate::tensor::for_each_dtype!(impl_cpu_element);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_output_bulk_write_uses_final_aligned_storage() {
        let storage = <u8 as CpuElement>::into_cpu_storage_writer(5, |output| {
            output.extend_from_slice(&[1, 2])?;
            output.extend_from_slice(&[3, 4, 5])
        })
        .unwrap();

        assert_eq!(u8::cpu_storage_as_slice(&storage).unwrap(), [1, 2, 3, 4, 5]);
        assert_eq!(
            storage.base_ptr() as usize % crate::CPU_STORAGE_ALIGNMENT,
            0
        );
    }

    #[test]
    fn exact_output_bulk_write_rejects_overflow() {
        let error = <u8 as CpuElement>::into_cpu_storage_writer(2, |output| {
            output.extend_from_slice(&[1, 2, 3])
        })
        .unwrap_err();

        assert!(matches!(error, Error::StorageOutOfBounds));
    }
}
