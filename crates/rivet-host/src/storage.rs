use crate::{AlignedBuffer, DType};
use half::{bf16, f16};

#[derive(Debug, Clone)]
pub enum HostStorage {
    U8(AlignedBuffer<u8>),
    U32(AlignedBuffer<u32>),
    I16(AlignedBuffer<i16>),
    I32(AlignedBuffer<i32>),
    I64(AlignedBuffer<i64>),
    BF16(AlignedBuffer<bf16>),
    F16(AlignedBuffer<f16>),
    F32(AlignedBuffer<f32>),
    F64(AlignedBuffer<f64>),
}

#[derive(Debug, Clone, Copy)]
pub enum HostStorageRef<'a> {
    U8(&'a [u8]),
    U32(&'a [u32]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    BF16(&'a [bf16]),
    F16(&'a [f16]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl HostStorageRef<'_> {
    pub fn dtype(self) -> DType {
        match self {
            Self::U8(_) => DType::U8,
            Self::U32(_) => DType::U32,
            Self::I16(_) => DType::I16,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::BF16(_) => DType::BF16,
            Self::F16(_) => DType::F16,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
        }
    }
}

#[derive(Debug)]
pub enum HostStorageMutRef<'a> {
    U8(&'a mut [u8]),
    U32(&'a mut [u32]),
    I16(&'a mut [i16]),
    I32(&'a mut [i32]),
    I64(&'a mut [i64]),
    BF16(&'a mut [bf16]),
    F16(&'a mut [f16]),
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl HostStorageMutRef<'_> {
    pub fn dtype(&self) -> DType {
        match self {
            Self::U8(_) => DType::U8,
            Self::U32(_) => DType::U32,
            Self::I16(_) => DType::I16,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::BF16(_) => DType::BF16,
            Self::F16(_) => DType::F16,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
        }
    }
}

impl HostStorage {
    pub fn dtype(&self) -> DType {
        match self {
            Self::U8(_) => DType::U8,
            Self::U32(_) => DType::U32,
            Self::I16(_) => DType::I16,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::BF16(_) => DType::BF16,
            Self::F16(_) => DType::F16,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::U8(data) => data.len(),
            Self::U32(data) => data.len(),
            Self::I16(data) => data.len(),
            Self::I32(data) => data.len(),
            Self::I64(data) => data.len(),
            Self::BF16(data) => data.len(),
            Self::F16(data) => data.len(),
            Self::F32(data) => data.len(),
            Self::F64(data) => data.len(),
        }
    }

    /// Byte length of the initialized allocation.
    pub fn nbytes(&self) -> usize {
        self.len() * self.dtype().size_in_bytes()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the backing allocation base address.
    ///
    /// For an empty storage no allocation exists, so the returned dangling
    /// address must not be dereferenced. Non-empty Rivet-owned allocations
    /// satisfy [`crate::HOST_STORAGE_ALIGNMENT`].
    pub fn base_ptr(&self) -> *const u8 {
        match self {
            Self::U8(data) => data.base_ptr(),
            Self::U32(data) => data.base_ptr(),
            Self::I16(data) => data.base_ptr(),
            Self::I32(data) => data.base_ptr(),
            Self::I64(data) => data.base_ptr(),
            Self::BF16(data) => data.base_ptr(),
            Self::F16(data) => data.base_ptr(),
            Self::F32(data) => data.base_ptr(),
            Self::F64(data) => data.base_ptr(),
        }
    }

    /// Returns the alignment guaranteed for the backing allocation.
    pub fn base_alignment(&self) -> usize {
        match self {
            Self::U8(data) => data.alignment(),
            Self::U32(data) => data.alignment(),
            Self::I16(data) => data.alignment(),
            Self::I32(data) => data.alignment(),
            Self::I64(data) => data.alignment(),
            Self::BF16(data) => data.alignment(),
            Self::F16(data) => data.alignment(),
            Self::F32(data) => data.alignment(),
            Self::F64(data) => data.alignment(),
        }
    }

    pub fn as_ref(&self) -> HostStorageRef<'_> {
        match self {
            Self::U8(data) => HostStorageRef::U8(data.as_slice()),
            Self::U32(data) => HostStorageRef::U32(data.as_slice()),
            Self::I16(data) => HostStorageRef::I16(data.as_slice()),
            Self::I32(data) => HostStorageRef::I32(data.as_slice()),
            Self::I64(data) => HostStorageRef::I64(data.as_slice()),
            Self::BF16(data) => HostStorageRef::BF16(data.as_slice()),
            Self::F16(data) => HostStorageRef::F16(data.as_slice()),
            Self::F32(data) => HostStorageRef::F32(data.as_slice()),
            Self::F64(data) => HostStorageRef::F64(data.as_slice()),
        }
    }

    pub fn as_mut(&mut self) -> HostStorageMutRef<'_> {
        match self {
            Self::U8(data) => HostStorageMutRef::U8(data.as_mut_slice()),
            Self::U32(data) => HostStorageMutRef::U32(data.as_mut_slice()),
            Self::I16(data) => HostStorageMutRef::I16(data.as_mut_slice()),
            Self::I32(data) => HostStorageMutRef::I32(data.as_mut_slice()),
            Self::I64(data) => HostStorageMutRef::I64(data.as_mut_slice()),
            Self::BF16(data) => HostStorageMutRef::BF16(data.as_mut_slice()),
            Self::F16(data) => HostStorageMutRef::F16(data.as_mut_slice()),
            Self::F32(data) => HostStorageMutRef::F32(data.as_mut_slice()),
            Self::F64(data) => HostStorageMutRef::F64(data.as_mut_slice()),
        }
    }

    /// Alignment of the first element of a validated logical view.
    pub fn effective_alignment<L: HostLayout>(&self, layout: L) -> Result<usize, L::Error> {
        let offset = layout.byte_offset(self)?;
        Ok(crate::buffer::alignment_after_offset(
            self.base_alignment(),
            offset,
        ))
    }

    /// Materialize a logical view using the layout provider's conversion rules.
    pub fn to_dtype<L: HostLayout>(&self, layout: L, dtype: DType) -> Result<Self, L::Error> {
        layout.materialize(self, dtype)
    }
}

/// Layout-dependent operations are supplied by the tensor layer.
pub trait HostLayout {
    type Error;
    fn byte_offset(self, storage: &HostStorage) -> Result<usize, Self::Error>;
    fn materialize(self, storage: &HostStorage, dtype: DType) -> Result<HostStorage, Self::Error>;
}

macro_rules! from_buffer {
    ($ty:ty, $variant:ident) => {
        impl From<AlignedBuffer<$ty>> for HostStorage {
            fn from(data: AlignedBuffer<$ty>) -> Self {
                Self::$variant(data)
            }
        }
    };
}
crate::for_each_dtype!(from_buffer);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_views_preserve_the_owned_allocation() -> crate::Result<()> {
        let data = AlignedBuffer::from_slice(&[3i32, 7])?;
        let base = data.base_ptr();
        let mut storage = HostStorage::from(data);
        let HostStorageMutRef::I32(values) = storage.as_mut() else {
            panic!("wrong mutable dtype");
        };
        values[1] = 9;
        let HostStorageRef::I32(values) = storage.as_ref() else {
            panic!("wrong borrowed dtype");
        };
        assert_eq!(values, &[3, 9]);
        assert_eq!(storage.base_ptr(), base);
        assert_eq!(storage.nbytes(), 8);
        assert_eq!(storage.dtype(), DType::I32);
        Ok(())
    }
}
