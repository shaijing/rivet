use crate::Result;
pub use rivet_host::{AlignedBuffer, AlignedBufferBuilder, HOST_STORAGE_ALIGNMENT};

pub(in crate::host_kernels) fn aligned_try_iter<T, I>(iter: I) -> Result<AlignedBuffer<T>>
where
    I: ExactSizeIterator<Item = Result<T>>,
{
    let mut builder = AlignedBufferBuilder::new(iter.len())?;
    for value in iter {
        builder.write_next(value?)?;
    }
    Ok(builder.finish()?)
}

pub(in crate::host_kernels) fn aligned_one<T>(value: T) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(1)?;
    builder.write_next(value)?;
    Ok(builder.finish()?)
}
