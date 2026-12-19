//! Dense row-major views. The shape and storage are borrowed together.
use crate::{DType, Error, HostStorageMutRef, HostStorageRef, Result, WithDType};
use half::{bf16, f16};

mod private {
    pub trait Sealed {}
}

/// The nine fixed-width scalar types with an exact Rivet host representation.
pub trait BufferElement: WithDType + private::Sealed {
    #[doc(hidden)]
    fn read(storage: HostStorageRef<'_>) -> Result<&[Self]>;
    #[doc(hidden)]
    fn write(storage: HostStorageMutRef<'_>) -> Result<&mut [Self]>;
}

macro_rules! element {
    ($ty:ty, $kind:ident) => {
        impl private::Sealed for $ty {}
        impl BufferElement for $ty {
            fn read(storage: HostStorageRef<'_>) -> Result<&[Self]> {
                match storage {
                    HostStorageRef::$kind(data) => Ok(data),
                    other => Err(Error::BufferDType {
                        expected: Self::DTYPE,
                        actual: other.dtype(),
                    }),
                }
            }
            fn write(storage: HostStorageMutRef<'_>) -> Result<&mut [Self]> {
                match storage {
                    HostStorageMutRef::$kind(data) => Ok(data),
                    other => Err(Error::BufferDType {
                        expected: Self::DTYPE,
                        actual: other.dtype(),
                    }),
                }
            }
        }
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
    pub fn from_storage(storage: HostStorageRef<'a>, shape: &'a [usize]) -> Result<Self> {
        Self::new(T::read(storage)?, shape)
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
    pub fn from_storage(storage: HostStorageMutRef<'a>, shape: &'a [usize]) -> Result<Self> {
        Self::new(T::write(storage)?, shape)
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
