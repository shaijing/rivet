use crate::Result;
use crate::backend::native::buffer::{AlignedBuffer, AlignedBufferBuilder};

/// A statically dispatched writer for a fixed-size tensor output.
///
/// The writer owns the final aligned allocation and requires callers to write
/// exactly one value per output element before it is finished.
pub struct ExactOutput<T> {
    pub(crate) builder: AlignedBufferBuilder<T>,
}

impl<T> ExactOutput<T> {
    pub(crate) fn new(len: usize) -> Result<Self> {
        Ok(Self {
            builder: AlignedBufferBuilder::new(len)?,
        })
    }

    #[inline]
    pub fn write_next(&mut self, value: T) -> Result<()> {
        self.builder.write_next(value)
    }

    /// Copy a typed slice into the remaining final output allocation.
    ///
    /// This keeps bulk cache and tensor builders on the statically dispatched
    /// writer path instead of paying one callback per element.
    #[inline]
    pub fn extend_from_slice(&mut self, values: &[T]) -> Result<()>
    where
        T: Copy,
    {
        self.builder.extend_from_slice(values)
    }

    /// Write a statically typed group of values after checking its capacity once.
    #[inline]
    pub fn extend_exact(&mut self, values: impl ExactSizeIterator<Item = T>) -> Result<()>
    where
        T: Copy,
    {
        self.builder.extend_exact(values)
    }

    /// Fill the next `count` slots with the same value.
    #[inline]
    pub fn extend_repeated(&mut self, value: T, count: usize) -> Result<()>
    where
        T: Copy,
    {
        self.builder.extend_repeated(value, count)
    }

    /// Append RGB pixels as three consecutive planes in the final allocation.
    #[inline]
    pub fn extend_planar_rgb(&mut self, pixels: impl ExactSizeIterator<Item = [T; 3]>) -> Result<()>
    where
        T: Copy,
    {
        self.builder.extend_planar_rgb(pixels)
    }

    pub(crate) fn finish(self) -> Result<AlignedBuffer<T>> {
        self.builder.finish()
    }
}
