use crate::{Error, Result, TensorAllocator};
use std::alloc::{Allocator, Layout};
use std::mem::{self, ManuallyDrop, MaybeUninit};
use std::ops::Deref;
use std::ptr::{self, NonNull};

/// Alignment guaranteed for every non-empty Rivet-owned CPU allocation.
pub const CPU_STORAGE_ALIGNMENT: usize = 256;

/// A fixed-length, fully initialized, immutable-after-publication allocation.
///
/// The allocation address is stable for the lifetime of the buffer. Mutable
/// construction is intentionally exposed through [`AlignedBufferBuilder`]
/// instead of this type.
#[derive(Debug)]
pub(crate) struct AlignedBuffer<T> {
    ptr: NonNull<T>,
    len: usize,
}

impl<T> AlignedBuffer<T> {
    pub(crate) fn from_slice(values: &[T]) -> Result<Self>
    where
        T: Copy,
    {
        let mut builder = AlignedBufferBuilder::new(values.len())?;
        builder.extend_from_slice(values)?;
        builder.finish()
    }

    pub(crate) fn from_vec(values: Vec<T>) -> Result<Self>
    where
        T: Copy,
    {
        Self::from_slice(&values)
    }

    pub(crate) fn try_clone(&self) -> Result<Self>
    where
        T: Copy,
    {
        Self::from_slice(self.as_slice())
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    pub(crate) fn base_ptr(&self) -> *const u8 {
        self.as_ptr().cast()
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: a finished buffer contains exactly `len` initialized T
        // values, and `ptr` remains valid until this buffer is dropped.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: a finished buffer contains exactly `len` initialized T
        // values, and the unique `&mut self` excludes other accesses.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub(crate) fn alignment(&self) -> usize {
        allocation_alignment::<T>()
    }

    #[cfg(test)]
    pub(crate) fn is_aligned_to(&self, alignment: usize) -> bool {
        self.is_empty() || (alignment != 0 && (self.as_ptr() as usize).is_multiple_of(alignment))
    }
}

impl<T> AsRef<[T]> for AlignedBuffer<T> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> Deref for AlignedBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> Clone for AlignedBuffer<T> {
    fn clone(&self) -> Self {
        self.try_clone()
            .expect("AlignedBuffer clone allocation failed")
    }
}

unsafe impl<T: Send> Send for AlignedBuffer<T> {}
unsafe impl<T: Sync> Sync for AlignedBuffer<T> {}

impl<T> Drop for AlignedBuffer<T> {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }

        // SAFETY: all `len` elements are initialized after `finish`, and the
        // allocation layout is reconstructed from the immutable type/length
        // pair used to allocate it.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len));
            TensorAllocator.deallocate(
                self.ptr.cast::<u8>(),
                allocation_layout_unchecked::<T>(self.len),
            );
        }
    }
}

/// Construction-only owner for an aligned allocation containing possibly
/// uninitialized elements.
pub(crate) struct AlignedBufferBuilder<T> {
    ptr: NonNull<MaybeUninit<T>>,
    len: usize,
    initialized: usize,
}

impl<T> AlignedBufferBuilder<T> {
    pub(crate) fn new(len: usize) -> Result<Self> {
        let layout = allocation_layout::<T>(len)?;
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len,
                initialized: 0,
            });
        }

        let ptr = TensorAllocator
            .allocate(layout)
            .map_err(|_| Error::AllocationFailed {
                bytes: layout.size(),
                alignment: layout.align(),
            })?
            .cast::<MaybeUninit<T>>();

        Ok(Self {
            ptr,
            len,
            initialized: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn remaining(&self) -> usize {
        self.len - self.initialized
    }

    #[inline]
    pub(crate) fn write_next(&mut self, value: T) -> Result<()> {
        if self.initialized >= self.len {
            return Err(Error::StorageOutOfBounds);
        }

        // SAFETY: the bounds check above selects the next uninitialized slot
        // inside the allocation owned by this builder.
        unsafe {
            self.ptr
                .as_ptr()
                .add(self.initialized)
                .write(MaybeUninit::new(value));
        }
        self.initialized += 1;
        Ok(())
    }

    #[inline]
    pub(crate) fn extend_repeated(&mut self, value: T, count: usize) -> Result<()>
    where
        T: Copy,
    {
        let end = self
            .initialized
            .checked_add(count)
            .filter(|end| *end <= self.len)
            .ok_or(Error::StorageOutOfBounds)?;
        // SAFETY: this range is the checked, uninitialized tail of the buffer.
        let slots = unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(self.initialized), count)
        };
        slots.fill(MaybeUninit::new(value));
        self.initialized = end;
        Ok(())
    }

    #[inline]
    pub(crate) fn extend_exact(
        &mut self,
        mut values: impl ExactSizeIterator<Item = T>,
    ) -> Result<()>
    where
        T: Copy,
    {
        let count = values.len();
        let end = self
            .initialized
            .checked_add(count)
            .ok_or(Error::StorageOutOfBounds)?;
        if end > self.len {
            return Err(Error::StorageOutOfBounds);
        }
        // SAFETY: the checked range is inside the allocation and spans only
        // uninitialized slots. Copy values need no drop if iteration fails.
        let slots = unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(self.initialized), count)
        };
        for slot in slots {
            // Construct the error only on exhaustion. Eager ok_or can emit
            // an Error destructor call for every successfully written pixel.
            let Some(value) = values.next() else {
                return Err(Error::StorageOutOfBounds);
            };
            slot.write(value);
        }
        if values.next().is_some() {
            return Err(Error::StorageOutOfBounds);
        }
        self.initialized = end;
        Ok(())
    }

    #[inline]
    pub(crate) fn extend_planar_rgb(
        &mut self,
        mut pixels: impl ExactSizeIterator<Item = [T; 3]>,
    ) -> Result<()>
    where
        T: Copy,
    {
        let count = pixels.len();
        let end = count
            .checked_mul(3)
            .and_then(|values| self.initialized.checked_add(values))
            .filter(|end| *end <= self.len)
            .ok_or(Error::StorageOutOfBounds)?;

        // SAFETY: the checked range covers only the uninitialized tail and
        // split_at_mut makes all three planes disjoint. Copy values need no
        // drop even if an iterator returns an incorrect number of pixels.
        let slots = unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr.as_ptr().add(self.initialized),
                end - self.initialized,
            )
        };
        let (red, rest) = slots.split_at_mut(count);
        let (green, blue) = rest.split_at_mut(count);
        for ((red, green), blue) in red.iter_mut().zip(green).zip(blue) {
            let Some([r, g, b]) = pixels.next() else {
                return Err(Error::StorageOutOfBounds);
            };
            red.write(r);
            green.write(g);
            blue.write(b);
        }
        if pixels.next().is_some() {
            return Err(Error::StorageOutOfBounds);
        }
        self.initialized = end;
        Ok(())
    }

    pub(crate) fn extend_from_slice(&mut self, values: &[T]) -> Result<()>
    where
        T: Copy,
    {
        let end = self
            .initialized
            .checked_add(values.len())
            .ok_or(Error::StorageOutOfBounds)?;
        if end > self.len {
            return Err(Error::StorageOutOfBounds);
        }
        if values.is_empty() {
            return Ok(());
        }

        // SAFETY: `end <= len` was checked above, the destination is the
        // builder's still-uninitialized tail, and Copy values cannot overlap
        // the destination through this separate allocation.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.ptr.as_ptr().cast::<T>().add(self.initialized),
                values.len(),
            );
        }
        self.initialized = end;
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<AlignedBuffer<T>> {
        if self.initialized != self.len {
            return Err(Error::UninitializedStorage {
                initialized: self.initialized,
                len: self.len,
            });
        }

        let this = ManuallyDrop::new(self);
        Ok(AlignedBuffer {
            ptr: this.ptr.cast::<T>(),
            len: this.len,
        })
    }

    /// Output pointer for native kernels with multiple simultaneous destinations.
    /// Valid only until the builder is dropped or consumed.
    #[cfg(feature = "autograd")]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr().cast::<T>()
    }

    /// Publish an output buffer initialized in one native call.
    ///
    /// # Safety
    /// Every element must be initialized with a valid T, and the kernel
    /// must have relinquished all access to the allocation.
    #[cfg(feature = "autograd")]
    pub(crate) unsafe fn assume_initialized(&mut self)
    where
        T: Copy,
    {
        debug_assert_eq!(self.initialized, 0);
        self.initialized = self.len;
    }

    /// Let a kernel initialize the entire scratch allocation in place.
    ///
    /// # Safety
    /// The callback may write at most `self.len` elements and must initialize
    /// every element if it returns true. It must never read uninitialized
    /// elements or retain the pointer. Failed writes are discarded.
    pub(crate) unsafe fn try_initialize(&mut self, write: impl FnOnce(*mut T) -> bool) -> bool
    where
        T: Copy,
    {
        debug_assert_eq!(self.initialized, 0);
        if !write(self.ptr.as_ptr().cast::<T>()) {
            return false;
        }
        self.initialized = self.len;
        true
    }
}

impl<T> Drop for AlignedBufferBuilder<T> {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }

        // SAFETY: only the initialized prefix contains T values. The
        // allocation layout is the same one used by `new`.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr().cast::<T>(),
                self.initialized,
            ));
            TensorAllocator.deallocate(
                self.ptr.cast::<u8>(),
                allocation_layout_unchecked::<T>(self.len),
            );
        }
    }
}

fn allocation_alignment<T>() -> usize {
    CPU_STORAGE_ALIGNMENT.max(mem::align_of::<T>())
}

pub(crate) fn alignment_after_offset(base_alignment: usize, byte_offset: usize) -> usize {
    if byte_offset == 0 {
        return base_alignment;
    }
    base_alignment.min(byte_offset.isolate_lowest_one())
}

fn allocation_layout<T>(len: usize) -> Result<Layout> {
    if mem::size_of::<T>() == 0 {
        return Err(Error::UnsupportedZeroSizedType);
    }
    let bytes = len
        .checked_mul(mem::size_of::<T>())
        .ok_or(Error::StorageOutOfBounds)?;
    Layout::from_size_align(bytes, allocation_alignment::<T>()).map_err(|_| {
        Error::AllocationFailed {
            bytes,
            alignment: allocation_alignment::<T>(),
        }
    })
}

unsafe fn allocation_layout_unchecked<T>(len: usize) -> Layout {
    let bytes = len * mem::size_of::<T>();
    // SAFETY: this helper is only called after `allocation_layout` succeeded;
    // T is non-zero-sized and the alignment is a valid power of two.
    unsafe { Layout::from_size_align_unchecked(bytes, allocation_alignment::<T>()) }
}

#[cfg(test)]
mod tests {
    use super::{AlignedBuffer, AlignedBufferBuilder, CPU_STORAGE_ALIGNMENT};
    use crate::Error;
    use half::{bf16, f16};
    use std::fmt::Debug;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Arc, atomic::AtomicUsize, atomic::Ordering};

    fn assert_dtype<T>(sample: T)
    where
        T: Copy + Debug + PartialEq,
    {
        let lengths = [0, 1, 2, 3, 31, 32, 63, 64, 65, 1024];
        for len in lengths {
            let values = vec![sample; len];
            let from_slice = AlignedBuffer::from_slice(&values).unwrap();
            assert_eq!(from_slice.len(), len);
            assert_eq!(from_slice.as_slice(), values.as_slice());
            assert_eq!(from_slice.alignment(), CPU_STORAGE_ALIGNMENT);
            assert!(from_slice.is_aligned_to(CPU_STORAGE_ALIGNMENT));
            if len > 0 {
                assert!(!from_slice.is_aligned_to(0));
            }

            let from_vec = AlignedBuffer::from_vec(values.clone()).unwrap();
            assert_eq!(from_vec.as_slice(), values.as_slice());

            let cloned = from_slice.try_clone().unwrap();
            assert_eq!(cloned.as_slice(), values.as_slice());
        }
    }

    #[test]
    fn every_supported_dtype_preserves_values_and_alignment() {
        assert_dtype(7u8);
        assert_dtype(7u32);
        assert_dtype(7i16);
        assert_dtype(7i32);
        assert_dtype(7i64);
        assert_dtype(bf16::from_f32(7.0));
        assert_dtype(f16::from_f32(7.0));
        assert_dtype(7.0f32);
        assert_dtype(7.0f64);
    }

    #[test]
    fn builder_supports_sequential_and_bulk_writes() {
        let mut builder = AlignedBufferBuilder::<u32>::new(4).unwrap();
        builder.write_next(1).unwrap();
        builder.extend_from_slice(&[2, 3, 4]).unwrap();
        assert_eq!(builder.remaining(), 0);
        assert_eq!(builder.finish().unwrap().as_slice(), &[1, 2, 3, 4]);
    }

    #[test]
    fn planar_rgb_writer_appends_three_planes() {
        let mut builder = AlignedBufferBuilder::new(7).unwrap();
        builder.write_next(0u8).unwrap();
        assert!(
            builder
                .extend_planar_rgb([[1, 2, 3]; 3].into_iter())
                .is_err()
        );
        assert_eq!(builder.remaining(), 6);
        builder
            .extend_planar_rgb([[1, 3, 5], [2, 4, 6]].into_iter())
            .unwrap();
        assert_eq!(builder.finish().unwrap().as_slice(), &[0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn exact_extension_rejects_incorrect_length_without_advancing() {
        struct IncorrectLength(std::array::IntoIter<u8, 2>, usize);
        impl Iterator for IncorrectLength {
            type Item = u8;
            fn next(&mut self) -> Option<u8> {
                self.0.next()
            }
            fn size_hint(&self) -> (usize, Option<usize>) {
                (self.1, Some(self.1))
            }
        }
        impl ExactSizeIterator for IncorrectLength {}

        let mut rgb = AlignedBufferBuilder::<u8>::new(9).unwrap();
        for reported in [1, 3] {
            let pairs = IncorrectLength([8, 9].into_iter(), reported);
            assert!(rgb.extend_planar_rgb(pairs.map(|x| [x; 3])).is_err());
            assert_eq!(rgb.remaining(), 9);
        }
        rgb.extend_planar_rgb([[1, 4, 7], [2, 5, 8], [3, 6, 9]].into_iter())
            .unwrap();
        assert_eq!(
            rgb.finish().unwrap().as_slice(),
            &[1, 2, 3, 4, 5, 6, 7, 8, 9]
        );

        let mut builder = AlignedBufferBuilder::<u8>::new(4).unwrap();
        builder.write_next(1).unwrap();
        for reported in [1, 3, 4] {
            assert!(
                builder
                    .extend_exact(IncorrectLength([8, 9].into_iter(), reported))
                    .is_err()
            );
            assert_eq!(builder.remaining(), 3);
        }
        builder.extend_exact([2, 3, 4].into_iter()).unwrap();
        assert_eq!(builder.finish().unwrap().as_slice(), &[1, 2, 3, 4]);
    }

    #[test]
    fn empty_buffer_does_not_allocate() {
        let buffer = AlignedBuffer::<u64>::from_slice(&[]).unwrap();
        assert!(buffer.is_empty());
        assert_eq!(buffer.len(), 0);
        assert!(buffer.as_slice().is_empty());
        assert!(buffer.is_aligned_to(CPU_STORAGE_ALIGNMENT));

        let mut builder = AlignedBufferBuilder::<u64>::new(0).unwrap();
        builder.extend_from_slice(&[]).unwrap();
        assert_eq!(builder.remaining(), 0);
        assert!(builder.finish().unwrap().is_empty());
    }

    #[test]
    fn builder_rejects_incomplete_and_overfilled_buffers() {
        let mut incomplete = AlignedBufferBuilder::<u8>::new(2).unwrap();
        incomplete.write_next(1).unwrap();
        assert!(matches!(
            incomplete.finish(),
            Err(Error::UninitializedStorage {
                initialized: 1,
                len: 2
            })
        ));

        let mut full = AlignedBufferBuilder::<u8>::new(1).unwrap();
        full.write_next(1).unwrap();
        assert!(matches!(full.write_next(2), Err(Error::StorageOutOfBounds)));

        let mut bulk = AlignedBufferBuilder::<u8>::new(2).unwrap();
        assert!(matches!(
            bulk.extend_from_slice(&[1, 2, 3]),
            Err(Error::StorageOutOfBounds)
        ));
    }

    #[test]
    fn builder_rejects_zero_sized_types_and_overflow() {
        assert!(matches!(
            AlignedBufferBuilder::<()>::new(1),
            Err(Error::UnsupportedZeroSizedType)
        ));
        assert!(matches!(
            AlignedBufferBuilder::<u64>::new(usize::MAX),
            Err(Error::StorageOutOfBounds | Error::AllocationFailed { .. })
        ));
    }

    #[derive(Debug)]
    struct DropProbe(Arc<AtomicUsize>);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn builder_and_finished_buffer_drop_initialized_values() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut builder = AlignedBufferBuilder::<DropProbe>::new(3).unwrap();
            for _ in 0..2 {
                builder.write_next(DropProbe(Arc::clone(&drops))).unwrap();
            }
        }
        assert_eq!(drops.load(Ordering::Relaxed), 2);

        {
            let mut builder = AlignedBufferBuilder::<DropProbe>::new(2).unwrap();
            for _ in 0..2 {
                builder.write_next(DropProbe(Arc::clone(&drops))).unwrap();
            }
            let buffer = builder.finish().unwrap();
            assert_eq!(drops.load(Ordering::Relaxed), 2);
            drop(buffer);
        }
        assert_eq!(drops.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn builder_drop_is_panic_safe_for_initialized_prefix() {
        let drops = Arc::new(AtomicUsize::new(0));
        let panic_result = catch_unwind(AssertUnwindSafe({
            let drops = Arc::clone(&drops);
            move || {
                let mut builder = AlignedBufferBuilder::<DropProbe>::new(2).unwrap();
                builder
                    .write_next(DropProbe(drops))
                    .expect("first write should fit");
                panic!("abort construction");
            }
        }));

        assert!(panic_result.is_err());
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }
}
