//! CPU call-frame boundary. A descriptor checks representation and extent,
//! but grants no Rust borrow until the handler has checked aliasing.
use crate::{BufferElement, BufferMut, BufferRef, DType};
use rivet_pjrt::ffi::{FfiBuffer, FfiBufferType, FfiError};
use std::{marker::PhantomData, ptr::NonNull, slice};

fn invalid(e: impl std::fmt::Display) -> FfiError {
    FfiError::invalid_argument(e.to_string())
}

pub(super) fn dtype(b: &FfiBuffer<'_>) -> Result<DType, FfiError> {
    macro_rules! check {
        ($ty:ty,$kind:ident) => {
            if b.element_type() == FfiBufferType::$kind {
                return Ok(DType::$kind);
            }
        };
    }
    crate::tensor::for_each_dtype!(check);
    Err(invalid("unsupported host buffer dtype"))
}

pub(super) struct CpuBuffer<'a, T: BufferElement> {
    ptr: NonNull<T>,
    shape: Vec<usize>,
    len: usize,
    end: usize,
    frame: PhantomData<&'a ()>,
}

impl<'a, T: BufferElement> CpuBuffer<'a, T> {
    pub(super) fn new(buffer: &'a FfiBuffer<'_>) -> Result<Self, FfiError> {
        if dtype(buffer)? != T::DTYPE {
            return Err(invalid("host buffer dtype mismatch"));
        }
        let shape = buffer
            .dimensions()
            .iter()
            .map(|&n| usize::try_from(n).map_err(invalid))
            .collect::<Result<Vec<_>, _>>()?;
        // SAFETY: extract only an address from this live CPU frame.
        Self::from_parts(unsafe { buffer.data() }.cast::<T>(), shape)
    }

    fn from_parts(data: *mut T, shape: Vec<usize>) -> Result<Self, FfiError> {
        let len = rivet_host::checked_element_count(&shape).map_err(invalid)?;
        // XLA may use a null address for an empty buffer.
        let ptr = if len == 0 {
            NonNull::dangling()
        } else {
            NonNull::new(data).ok_or_else(|| invalid("null host buffer"))?
        };
        let bytes = len
            .checked_mul(size_of::<T>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid("host buffer size overflow"))?;
        let end = ptr
            .addr()
            .get()
            .checked_add(bytes)
            .ok_or_else(|| invalid("host address overflow"))?;
        if !ptr.is_aligned() {
            return Err(invalid("unaligned host buffer"));
        }
        Ok(Self {
            ptr,
            shape,
            len,
            end,
            frame: PhantomData,
        })
    }

    pub(super) fn overlaps(&self, other: &Self) -> bool {
        self.len != 0
            && other.len != 0
            && self.ptr.addr().get() < other.end
            && other.ptr.addr().get() < self.end
    }

    /// # Safety
    /// The frame must supply initialized dense CPU input with no concurrent
    /// writes for the returned borrow.
    pub(super) unsafe fn input(&self) -> Result<BufferRef<'_, T>, FfiError> {
        // SAFETY: new checked alignment, dtype and size. Caller verifies access.
        let data = unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) };
        BufferRef::new(data, &self.shape).map_err(invalid)
    }

    /// # Safety
    /// The destination must be an exclusive dense CPU output. A source
    /// pointer must provide len initialized elements, possibly overlapping
    /// the destination, with no outstanding references into the write range.
    unsafe fn initialize(
        &mut self,
        source: Option<*const T>,
    ) -> Result<BufferMut<'_, T>, FfiError> {
        let dst = self.ptr.as_ptr();
        // SAFETY: initialize every element before constructing a Rust slice.
        // BufferElement is sealed to numeric types with a valid all-zero value.
        let data = unsafe {
            match source {
                Some(src) => std::ptr::copy(src, dst, self.len),
                None => dst.write_bytes(0, self.len),
            }
            slice::from_raw_parts_mut(dst, self.len)
        };
        BufferMut::new(data, &self.shape).map_err(invalid)
    }

    /// # Safety
    /// The frame must grant exclusive write access to the whole output.
    pub(super) unsafe fn output(
        &mut self,
        source: Option<&[T]>,
    ) -> Result<BufferMut<'_, T>, FfiError> {
        if source.is_some_and(|s| s.len() != self.len) {
            return Err(invalid("host output length mismatch"));
        }
        // SAFETY: source is initialized and length-checked, destination as above.
        unsafe { self.initialize(source.map(<[T]>::as_ptr)) }
    }

    /// # Safety
    /// As for initialize. TRSM may reuse its RHS allocation as the output.
    pub(super) unsafe fn output_from(
        &mut self,
        source: &Self,
    ) -> Result<BufferMut<'_, T>, FfiError> {
        if self.shape != source.shape {
            return Err(invalid("host result shape mismatch"));
        }
        // SAFETY: no references to the potentially aliased RHS are created.
        unsafe { self.initialize(Some(source.ptr.as_ptr())) }
    }
}

// Retain the typed descriptor until the frame-wide alias check has passed.
// The enum lives inline, with no per-buffer trait object allocation.
use half::{bf16, f16};
macro_rules! slots{
    ($($kind:ident:$ty:ty),+)=> {
        pub(super) enum Slot<'a>{ $($kind(CpuBuffer<'a,$ty>)),+ }
        impl<'a> Slot<'a>{
            pub(super) fn new(buffer:&'a FfiBuffer<'_>)->Result<Self,FfiError>{
                match dtype(buffer)?{
                    $(DType::$kind=>Ok(Self::$kind(CpuBuffer::new(buffer)?))),+
                }
            }
            pub(super) fn shape(&self)->&[usize]{
                match self{$(Self::$kind(b)=>&b.shape),+}
            }
            pub(super) fn range(&self)->std::ops::Range<usize>{
                match self{$(Self::$kind(b)=>b.ptr.addr().get()..b.end),+}
            }
            pub(super) fn kind(&self)->DType{
                match self{$(Self::$kind(_)=>DType::$kind),+}
            }
            /// # Safety
            /// Requires an initialized CPU input disjoint from all writes.
            pub(super) unsafe fn read(&self)->Result<crate::HostStorageRef<'_>,FfiError>{
                match self{$(Self::$kind(b)=>Ok(crate::HostStorageRef::$kind(unsafe{b.input()?}.as_slice()))),+}
            }
            /// # Safety
            /// Requires exclusive access to the entire CPU output.
            pub(super) unsafe fn write(&mut self)->Result<(&[usize],crate::HostStorageMutRef<'_>),FfiError>{
                match self{$(Self::$kind(b)=>{
                    let data=unsafe{b.output(None)?}.into_parts();
                    Ok((data.0,crate::HostStorageMutRef::$kind(data.1)))
                }),+}
            }
        }
    }
}
slots!(U8:u8,U32:u32,I16:i16,I32:i32,I64:i64,F16:f16,BF16:bf16,F32:f32,F64:f64);

#[cfg(test)]
mod tests {
    use super::CpuBuffer;
    use std::{mem::MaybeUninit, ptr};

    #[test]
    fn validates_ranges_before_borrowing() {
        type View<'a> = CpuBuffer<'a, f32>;
        assert!(View::from_parts(ptr::null_mut(), vec![]).is_err());
        assert!(View::from_parts(ptr::without_provenance_mut(1), vec![1]).is_err());
        assert!(View::from_parts(ptr::dangling_mut(), vec![usize::MAX]).is_err());
        assert!(View::from_parts(ptr::without_provenance_mut(usize::MAX - 3), vec![1]).is_err());
        let empty = View::from_parts(ptr::null_mut(), vec![0]).unwrap();
        // SAFETY: the empty view has no elements to read.
        assert!(unsafe { empty.input().unwrap() }.is_empty());
    }

    #[test]
    fn initializes_output_and_handles_rhs_overlap() {
        let mut data = [MaybeUninit::<i32>::uninit(); 4];
        let base = data.as_mut_ptr().cast::<i32>();
        let mut dst = CpuBuffer::from_parts(base, vec![4]).unwrap();
        // SAFETY: dst has exclusive access to four writable slots.
        unsafe {
            assert!(dst.output(Some(&[1])).is_err());
            assert_eq!(dst.output(None).unwrap().as_slice(), &[0; 4]);
            dst.output(Some(&[1, 2, 3, 4])).unwrap();
        }
        let src = CpuBuffer::from_parts(base, vec![3]).unwrap();
        let mut shifted = CpuBuffer::from_parts(base.wrapping_add(1), vec![3]).unwrap();
        let last = CpuBuffer::from_parts(base.wrapping_add(3), vec![1]).unwrap();
        assert!(src.overlaps(&shifted));
        assert!(!src.overlaps(&last));
        // SAFETY: the initialized source and writable destination share
        // two elements, with no live references into either range.
        let out = unsafe { shifted.output_from(&src).unwrap() };
        assert_eq!(out.as_slice(), &[1, 2, 3]);
    }
}
