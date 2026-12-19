use crate::{
    AlignedBuffer, AlignedBufferBuilder, BufferElement, HostStorage, HostStorageRef, Result,
};
use half::{bf16, f16};

/// Maps a scalar to the corresponding owned and borrowed storage variants.
pub trait HostElement: BufferElement {
    fn from_aligned(data: AlignedBuffer<Self>) -> HostStorage;
    fn into_host_storage(data: Vec<Self>) -> Result<HostStorage> {
        Ok(Self::from_aligned(AlignedBuffer::from_vec(data)?))
    }
    fn into_host_storage_iter(data: impl ExactSizeIterator<Item = Self>) -> Result<HostStorage> {
        Self::into_host_storage_writer(data.len(), |writer| writer.extend_exact(data))
    }
    fn try_into_host_storage_iter<E: From<crate::Error>>(
        data: impl ExactSizeIterator<Item = std::result::Result<Self, E>>,
    ) -> std::result::Result<HostStorage, E> {
        let mut out = AlignedBufferBuilder::new(data.len())?;
        for value in data {
            out.write_next(value?)?;
        }
        Ok(Self::from_aligned(out.finish()?))
    }
    fn into_host_storage_writer(
        len: usize,
        fill: impl FnOnce(&mut AlignedBufferBuilder<Self>) -> Result<()>,
    ) -> Result<HostStorage> {
        let mut out = AlignedBufferBuilder::new(len)?;
        fill(&mut out)?;
        Ok(Self::from_aligned(out.finish()?))
    }
    fn host_storage_as_slice(storage: &HostStorage) -> Result<&[Self]> {
        Self::read(storage.as_ref())
    }
    fn host_storage_ref_as_slice(storage: HostStorageRef<'_>) -> Result<&[Self]> {
        Self::read(storage)
    }
    fn host_storage_as_mut_slice(storage: &mut HostStorage) -> Result<&mut [Self]> {
        Self::write(storage.as_mut())
    }
}
macro_rules! element {
    ($ty:ty,$variant:ident) => {
        impl HostElement for $ty {
            fn from_aligned(data: AlignedBuffer<Self>) -> HostStorage {
                HostStorage::$variant(data)
            }
        }
    };
}
crate::for_each_dtype!(element);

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

        assert!(matches!(error, crate::Error::StorageOutOfBounds));
    }
}
