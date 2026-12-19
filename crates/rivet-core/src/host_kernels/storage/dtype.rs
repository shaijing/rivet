use super::{
    HostStorage, HostStorageRef,
    buffer::{AlignedBuffer, AlignedBufferBuilder},
};
use crate::{DType, Error, ExactOutput, Result, WithDType};
use half::{bf16, f16};

/// Typed access to host allocations.
pub trait HostElement: WithDType {
    fn into_host_storage(data: Vec<Self>) -> Result<HostStorage>;

    fn into_host_storage_iter<I>(data: I) -> Result<HostStorage>
    where
        I: ExactSizeIterator<Item = Self>;

    fn try_into_host_storage_iter<I>(data: I) -> Result<HostStorage>
    where
        I: ExactSizeIterator<Item = Result<Self>>;

    fn into_host_storage_with<F>(len: usize, fill: F) -> Result<HostStorage>
    where
        F: FnOnce(&mut dyn FnMut(Self) -> Result<()>) -> Result<()>,
        Self: Sized;

    fn into_host_storage_writer<F>(len: usize, fill: F) -> Result<HostStorage>
    where
        F: FnOnce(&mut ExactOutput<Self>) -> Result<()>,
        Self: Sized;

    fn host_storage_as_slice(storage: &HostStorage) -> Result<&[Self]>;

    fn host_storage_ref_as_slice(storage: HostStorageRef<'_>) -> Result<&[Self]> {
        Err(Error::UnexpectedDType {
            expected: Self::DTYPE,
            actual: storage.dtype(),
        })
    }

    fn host_storage_as_mut_slice(storage: &mut HostStorage) -> Result<&mut [Self]>;
}

pub(crate) trait IntoHostStorageBuffer: HostElement {
    fn into_host_storage_buffer(data: AlignedBuffer<Self>) -> HostStorage;
}

macro_rules! impl_host_element {
    ($ty:ty, $variant:ident) => {
        impl HostElement for $ty {
            fn into_host_storage(data: Vec<Self>) -> Result<HostStorage> {
                AlignedBuffer::from_vec(data)
                    .map(HostStorage::$variant)
                    .map_err(Into::into)
            }

            fn into_host_storage_iter<I>(data: I) -> Result<HostStorage>
            where
                I: ExactSizeIterator<Item = Self>,
            {
                let mut builder = AlignedBufferBuilder::new(data.len())?;
                for value in data {
                    builder.write_next(value)?;
                }
                builder
                    .finish()
                    .map(HostStorage::$variant)
                    .map_err(Into::into)
            }

            fn try_into_host_storage_iter<I>(data: I) -> Result<HostStorage>
            where
                I: ExactSizeIterator<Item = Result<Self>>,
            {
                let mut builder = AlignedBufferBuilder::new(data.len())?;
                for value in data {
                    builder.write_next(value?)?;
                }
                builder
                    .finish()
                    .map(HostStorage::$variant)
                    .map_err(Into::into)
            }

            fn into_host_storage_with<F>(len: usize, fill: F) -> Result<HostStorage>
            where
                F: FnOnce(&mut dyn FnMut(Self) -> Result<()>) -> Result<()>,
            {
                let mut builder = AlignedBufferBuilder::new(len)?;
                let mut write = |value| builder.write_next(value).map_err(Into::into);
                fill(&mut write)?;
                builder
                    .finish()
                    .map(HostStorage::$variant)
                    .map_err(Into::into)
            }

            fn into_host_storage_writer<F>(len: usize, fill: F) -> Result<HostStorage>
            where
                F: FnOnce(&mut ExactOutput<Self>) -> Result<()>,
            {
                let mut output = ExactOutput::new(len)?;
                fill(&mut output)?;
                output.finish().map(HostStorage::$variant)
            }

            fn host_storage_as_slice(storage: &HostStorage) -> Result<&[Self]> {
                match storage {
                    HostStorage::$variant(data) => Ok(data.as_slice()),
                    _ => Err(Error::UnexpectedDType {
                        expected: DType::$variant,
                        actual: storage.dtype(),
                    }),
                }
            }

            fn host_storage_ref_as_slice(storage: HostStorageRef<'_>) -> Result<&[Self]> {
                match storage {
                    HostStorageRef::$variant(data) => Ok(data),
                    _ => Err(Error::UnexpectedDType {
                        expected: DType::$variant,
                        actual: storage.dtype(),
                    }),
                }
            }

            fn host_storage_as_mut_slice(storage: &mut HostStorage) -> Result<&mut [Self]> {
                match storage {
                    HostStorage::$variant(data) => Ok(data.as_mut_slice()),
                    _ => Err(Error::UnexpectedDType {
                        expected: DType::$variant,
                        actual: storage.dtype(),
                    }),
                }
            }
        }

        impl IntoHostStorageBuffer for $ty {
            fn into_host_storage_buffer(data: AlignedBuffer<Self>) -> HostStorage {
                HostStorage::$variant(data)
            }
        }
    };
}

crate::tensor::for_each_dtype!(impl_host_element);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_output_bulk_write_uses_final_aligned_storage() {
        let storage = <u8 as HostElement>::into_host_storage_writer(5, |output| {
            output.extend_from_slice(&[1, 2])?;
            output.extend_from_slice(&[3, 4, 5])
        })
        .unwrap();

        assert_eq!(
            u8::host_storage_as_slice(&storage).unwrap(),
            [1, 2, 3, 4, 5]
        );
        assert_eq!(
            storage.base_ptr() as usize % crate::HOST_STORAGE_ALIGNMENT,
            0
        );
    }

    #[test]
    fn exact_output_bulk_write_rejects_overflow() {
        let error = <u8 as HostElement>::into_host_storage_writer(2, |output| {
            output.extend_from_slice(&[1, 2, 3])
        })
        .unwrap_err();

        assert!(matches!(error, Error::StorageOutOfBounds));
    }
}
