//! Dense row-major views. The shape and storage are borrowed together.

use half::{bf16, f16};

use crate::{
    AlignedBuffer, AlignedBufferBuilder, BufferView, BufferViewMut, DType, Error, HostBuffer,
    Result, WithDType,
};

mod private {
    pub trait Sealed {}
}

/// The nine fixed-width scalar types with an exact Rivet host representation.
pub trait BufferElement: WithDType + private::Sealed + bytemuck::Pod {
    fn into_buffer(data: Vec<Self>) -> Result<HostBuffer> {
        Ok(HostBuffer::from(AlignedBuffer::from_vec(data)?))
    }
    fn into_buffer_iter(data: impl ExactSizeIterator<Item = Self>) -> Result<HostBuffer> {
        Self::into_buffer_writer(data.len(), |writer| writer.extend_exact(data))
    }
    fn try_into_buffer_iter<E: From<crate::Error>>(
        data: impl ExactSizeIterator<Item = std::result::Result<Self, E>>,
    ) -> std::result::Result<HostBuffer, E> {
        let mut out = AlignedBufferBuilder::new(data.len())?;
        for value in data {
            out.write_next(value?)?;
        }
        Ok(HostBuffer::from(out.finish()?))
    }
    fn into_buffer_writer(
        len: usize,
        fill: impl FnOnce(&mut AlignedBufferBuilder<Self>) -> Result<()>,
    ) -> Result<HostBuffer> {
        let mut out = AlignedBufferBuilder::new(len)?;
        fill(&mut out)?;
        Ok(HostBuffer::from(out.finish()?))
    }
}
macro_rules! element {
    ($ty:ty, $kind:ident) => {
        impl private::Sealed for $ty {}
        impl BufferElement for $ty {}
    };
}
crate::for_each_dtype!(element);

/// A scalar has one element. Any zero extent makes the entire view empty.
pub fn checked_element_count(shape: &[usize]) -> Result<usize> {
    match shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) {
        Some(n) => Ok(n),
        None if shape.contains(&0) => Ok(0),
        None => Err(Error::ShapeElementCountOverflow),
    }
}

fn check(shape: &[usize], actual: usize) -> Result<()> {
    let expected = checked_element_count(shape)?;
    if actual != expected {
        return Err(Error::BufferLength { expected, actual });
    }
    Ok(())
}

/// A read-only borrow of initialized, contiguous host memory.
#[derive(Debug, Clone, Copy)]
pub struct BufferRef<'a, T: BufferElement> {
    data: &'a [T],
    shape: &'a [usize],
}

/// An exclusive borrow of initialized, contiguous host memory.
#[derive(Debug)]
pub struct BufferMut<'a, T: BufferElement> {
    data: &'a mut [T],
    shape: &'a [usize],
}

macro_rules! metadata {
    () => {
        pub fn shape(&self) -> &[usize] {
            self.shape
        }
        pub fn rank(&self) -> usize {
            self.shape.len()
        }
        pub fn dtype(&self) -> DType {
            T::DTYPE
        }
        pub fn len(&self) -> usize {
            self.data.len()
        }
        pub fn is_empty(&self) -> bool {
            self.data.is_empty()
        }
        pub fn nbytes(&self) -> usize {
            std::mem::size_of_val(self.data)
        }
    };
}

impl<'a, T: BufferElement> BufferRef<'a, T> {
    pub fn new(data: &'a [T], shape: &'a [usize]) -> Result<Self> {
        check(shape, data.len())?;
        Ok(Self { data, shape })
    }
    pub fn from_storage(storage: BufferView<'a>, shape: &'a [usize]) -> Result<Self> {
        Self::new(storage.as_slice()?, shape)
    }
    pub fn as_slice(&self) -> &'a [T] {
        self.data
    }
    metadata!();
}

impl<'a, T: BufferElement> BufferMut<'a, T> {
    pub fn new(data: &'a mut [T], shape: &'a [usize]) -> Result<Self> {
        check(shape, data.len())?;
        Ok(Self { data, shape })
    }
    pub fn from_storage(storage: BufferViewMut<'a>, shape: &'a [usize]) -> Result<Self> {
        Self::new(storage.into_mut_slice()?, shape)
    }
    pub fn as_slice(&self) -> &[T] {
        self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }
    /// Return the original borrowed shape and exclusive data together.
    pub fn into_parts(self) -> (&'a [usize], &'a mut [T]) {
        (self.shape, self.data)
    }
    pub fn into_mut_slice(self) -> &'a mut [T] {
        self.data
    }
    pub fn as_ref(&self) -> BufferRef<'_, T> {
        BufferRef {
            data: self.data,
            shape: self.shape,
        }
    }
    pub fn copy_from(&mut self, source: BufferRef<'_, T>) -> Result<()> {
        if self.shape != source.shape {
            return Err(Error::BufferShape {
                expected: self.shape.to_vec(),
                actual: source.shape.to_vec(),
            });
        }
        self.data.copy_from_slice(source.data);
        Ok(())
    }
    metadata!();
}
