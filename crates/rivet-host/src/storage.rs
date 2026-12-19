use crate::{AlignedBuffer, BufferElement, DType, Error, Result};

/// A dense allocation with a runtime scalar type. Cloning copies its data.
#[derive(Debug, Clone)]
pub struct HostBuffer {
    data: AlignedBuffer<u8>,
    dtype: DType,
}
impl<T: BufferElement> From<AlignedBuffer<T>> for HostBuffer {
    fn from(data: AlignedBuffer<T>) -> Self {
        Self {
            data: data.into_bytes(),
            dtype: T::DTYPE,
        }
    }
}

/// Runtime-typed bytes at an I/O boundary. Check the scalar type once before
/// entering a kernel, then use a typed slice or a shaped BufferRef.
#[derive(Debug, Clone, Copy)]
pub struct BufferView<'a> {
    data: &'a [u8],
    dtype: DType,
}
#[derive(Debug)]
pub struct BufferViewMut<'a> {
    data: &'a mut [u8],
    dtype: DType,
}

fn check<T: BufferElement>(dtype: DType) -> Result<()> {
    if dtype != T::DTYPE {
        return Err(Error::BufferDType {
            expected: T::DTYPE,
            actual: dtype,
        });
    }
    Ok(())
}
impl<'a> BufferView<'a> {
    pub fn new<T: BufferElement>(data: &'a [T]) -> Self {
        Self {
            data: bytemuck::cast_slice(data),
            dtype: T::DTYPE,
        }
    }
    pub fn from_bytes(data: &'a [u8], dtype: DType) -> Result<Self> {
        let width = dtype.size_in_bytes();
        if !data.len().is_multiple_of(width)
            || (!data.is_empty() && !data.as_ptr().addr().is_multiple_of(width))
        {
            return Err(Error::StorageOutOfBounds);
        }
        Ok(Self { data, dtype })
    }
    pub fn dtype(self) -> DType {
        self.dtype
    }
    pub fn bytes(self) -> &'a [u8] {
        self.data
    }
    pub fn as_slice<T: BufferElement>(self) -> Result<&'a [T]> {
        check::<T>(self.dtype)?;
        if self.data.is_empty() {
            return Ok(&[]);
        }
        bytemuck::try_cast_slice(self.data).map_err(|_| Error::StorageOutOfBounds)
    }
}
impl<'a> BufferViewMut<'a> {
    pub fn new<T: BufferElement>(data: &'a mut [T]) -> Self {
        Self {
            data: bytemuck::cast_slice_mut(data),
            dtype: T::DTYPE,
        }
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn as_mut_slice<T: BufferElement>(&mut self) -> Result<&mut [T]> {
        check::<T>(self.dtype)?;
        if self.data.is_empty() {
            return Ok(&mut []);
        }
        bytemuck::try_cast_slice_mut(self.data).map_err(|_| Error::StorageOutOfBounds)
    }
    pub fn into_mut_slice<T: BufferElement>(self) -> Result<&'a mut [T]> {
        check::<T>(self.dtype)?;
        if self.data.is_empty() {
            return Ok(&mut []);
        }
        bytemuck::try_cast_slice_mut(self.data).map_err(|_| Error::StorageOutOfBounds)
    }
}
impl HostBuffer {
    pub fn from_bytes(data: &[u8], dtype: DType) -> Result<Self> {
        if !data.len().is_multiple_of(dtype.size_in_bytes()) {
            return Err(Error::StorageOutOfBounds);
        }
        Ok(Self {
            data: AlignedBuffer::from_slice(data)?,
            dtype,
        })
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn len(&self) -> usize {
        self.data.len() / self.dtype.size_in_bytes()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn nbytes(&self) -> usize {
        self.data.len()
    }
    pub fn base_ptr(&self) -> *const u8 {
        self.data.base_ptr()
    }
    pub fn base_alignment(&self) -> usize {
        self.data.alignment()
    }
    pub fn view(&self) -> BufferView<'_> {
        BufferView {
            data: &self.data,
            dtype: self.dtype,
        }
    }
    pub fn view_mut(&mut self) -> BufferViewMut<'_> {
        BufferViewMut {
            data: self.data.as_mut_slice(),
            dtype: self.dtype,
        }
    }
    pub fn as_slice<T: BufferElement>(&self) -> Result<&[T]> {
        self.view().as_slice()
    }
    pub fn as_mut_slice<T: BufferElement>(&mut self) -> Result<&mut [T]> {
        self.view_mut().into_mut_slice()
    }
    /// Alignment of the first element of a validated logical view.
    pub fn effective_alignment<L: HostLayout>(
        &self,
        layout: L,
    ) -> std::result::Result<usize, L::Error> {
        let offset = layout.byte_offset(self)?;
        Ok(crate::buffer::alignment_after_offset(
            self.base_alignment(),
            offset,
        ))
    }

    /// Materialize a logical view using the layout provider's conversion rules.
    pub fn to_dtype<L: HostLayout>(
        &self,
        layout: L,
        dtype: DType,
    ) -> std::result::Result<Self, L::Error> {
        layout.materialize(self, dtype)
    }
}

/// Layout-dependent operations are supplied by the tensor layer.
pub trait HostLayout {
    type Error;
    fn byte_offset(self, storage: &HostBuffer) -> std::result::Result<usize, Self::Error>;
    fn materialize(
        self,
        storage: &HostBuffer,
        dtype: DType,
    ) -> std::result::Result<HostBuffer, Self::Error>;
}

#[cfg(test)]
mod tests {
    use crate::storage::*;

    #[test]
    fn typed_views_preserve_the_owned_allocation() -> crate::Result<()> {
        let data = AlignedBuffer::from_slice(&[3i32, 7])?;
        let base = data.base_ptr();
        let mut storage = HostBuffer::from(data);
        storage.as_mut_slice::<i32>()?[1] = 9;
        let values = storage.as_slice::<i32>()?;
        assert_eq!(values, &[3, 9]);
        assert_eq!(storage.base_ptr(), base);
        assert_eq!(storage.nbytes(), 8);
        assert_eq!(storage.dtype(), DType::I32);
        Ok(())
    }
}
