use std::alloc::{AllocError, Allocator, Global, GlobalAlloc, Layout};
use std::ptr::NonNull;

/// Uses mimalloc for Rivet-owned tensor buffers.
#[derive(Clone, Copy, Debug, Default)]
pub struct TensorAllocator;

impl TensorAllocator {
    /// Name of the tensor buffer allocator.
    pub const fn name(self) -> &'static str {
        "mimalloc"
    }
}

// SAFETY: all instances use mimalloc and can release
// each other's blocks. The allocator has no state or destructor.
unsafe impl Allocator for TensorAllocator {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() != 0 {
            // SAFETY: Layout is valid and nonempty.
            let ptr =
                NonNull::new(unsafe { mimalloc::MiMalloc.alloc(layout) }).ok_or(AllocError)?;
            #[cfg(feature = "bench-internals")]
            crate::bench::allocations::tensor_alloc(layout.size());
            return Ok(NonNull::slice_from_raw_parts(ptr, layout.size()));
        }
        Global.allocate(layout)
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() != 0 {
            // SAFETY: the caller supplies a live block allocated by this
            // backend and its fitting layout.
            #[cfg(feature = "bench-internals")]
            crate::bench::allocations::tensor_free(layout.size());
            unsafe { mimalloc::MiMalloc.dealloc(ptr.as_ptr(), layout) };
            return;
        }
        // SAFETY: the caller supplies a fitting layout for this block.
        unsafe { Global.deallocate(ptr, layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
