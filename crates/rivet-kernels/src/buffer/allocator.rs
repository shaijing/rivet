use std::alloc::{AllocError, Allocator, Global, Layout};
use std::ptr::NonNull;

#[cfg(feature = "mimalloc")]
use std::alloc::GlobalAlloc;
/// Allocator for Rivet-owned CPU tensor buffers. By default it delegates to the
/// application's Rust global allocator. The `mimalloc` feature selects
/// mimalloc for these allocations.
#[derive(Clone, Copy, Debug, Default)]
pub struct TensorAllocator;

impl TensorAllocator {
    /// Backend selected at build time.
    pub const fn name(self) -> &'static str {
        if cfg!(feature = "mimalloc") {
            "mimalloc"
        } else {
            "default"
        }
    }
}

// SAFETY: all instances use the same compile-time backend and can release
// each other's blocks. The allocator has no state or destructor.
unsafe impl Allocator for TensorAllocator {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        #[cfg(feature = "mimalloc")]
        if layout.size() != 0 {
            // SAFETY: Layout is valid and nonempty.
            let ptr =
                NonNull::new(unsafe { mimalloc::MiMalloc.alloc(layout) }).ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(ptr, layout.size()));
        }
        Global.allocate(layout)
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        #[cfg(feature = "mimalloc")]
        if layout.size() != 0 {
            // SAFETY: the caller supplies a live block allocated by this
            // backend and its fitting layout.
            unsafe { mimalloc::MiMalloc.dealloc(ptr.as_ptr(), layout) };
            return;
        }
        // SAFETY: the caller supplies a fitting layout for this block.
        unsafe { Global.deallocate(ptr, layout) };
    }
}

#[cfg(test)]
mod tests {
    use crate::buffer::allocator::*;

    #[test]
    fn supports_std_collections_and_aligned_empty_blocks() {
        let mut values = Vec::new_in(TensorAllocator);
        values.extend(0..128);
        assert_eq!(values.iter().sum::<i32>(), 8128);

        let layout = Layout::from_size_align(0, 256).unwrap();
        let block = TensorAllocator.allocate(layout).unwrap();
        assert_eq!(block.len(), 0);
        assert_eq!(block.cast::<u8>().as_ptr().addr() % 256, 0);
        // SAFETY: this pointer and layout are the empty block above.
        unsafe { TensorAllocator.deallocate(block.cast(), layout) };
    }
}
