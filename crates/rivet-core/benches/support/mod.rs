use rivet_core::Tensor;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAllocator;
static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, len: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, len) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

pub fn measure_allocations<T>(run: &impl Fn() -> T) -> (T, usize, usize) {
    std::hint::black_box(run());
    ALLOCATIONS.store(0, Ordering::Relaxed);
    #[cfg(feature = "bench-internals")]
    {
        use rivet_core::bench::allocations as counters;
        counters::TENSORS.store(0, Ordering::Relaxed);
        counters::COUNTING.store(true, Ordering::Relaxed);
    }
    COUNTING.store(true, Ordering::Relaxed);
    let result = std::hint::black_box(run());
    COUNTING.store(false, Ordering::Relaxed);
    let global = ALLOCATIONS.load(Ordering::Relaxed);
    #[cfg(feature = "bench-internals")]
    let tensors = {
        use rivet_core::bench::allocations as counters;
        counters::COUNTING.store(false, Ordering::Relaxed);
        counters::TENSORS.load(Ordering::Relaxed)
    };
    #[cfg(not(feature = "bench-internals"))]
    let tensors = 0;
    (result, global, tensors)
}

// Count Rust allocations in a separate warmed call, outside Criterion timing.
// Payload copies count logical bytes moved by copy operations, excluding
// arithmetic results, metadata and any packing internal to a GEMM provider.
pub fn report(id: &str, inputs: &[&Tensor], copy: bool, run: &impl Fn() -> Tensor) {
    let (result, global, tensors) = measure_allocations(run);
    let allocations = global + tensors;
    let shared = inputs.iter().any(|input| result.same_storage(input));
    let written = if shared { 0 } else { result.logical_bytes() };
    let copied = if copy { written } else { 0 };
    eprint!("{id} allocations={allocations} copied={copied} written={written}");
    #[cfg(feature = "bench-internals")]
    eprint!(" tensors={tensors} global={global}");
    for input in inputs {
        eprint!(
            " {:?} {:?} stride={:?}",
            input.dtype(),
            input.dims(),
            input.stride()
        );
    }
    eprintln!();
}
