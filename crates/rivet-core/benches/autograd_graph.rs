//! Measure allocation traffic separately from wall time. Run with
//! RAYON_NUM_THREADS=1 in a fresh process pinned to one CPU.
use rivet_core::{DType, Device, Tensor, TensorAllocator};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

#[cfg(feature = "autograd")]
#[path = "autograd_graph/policies.rs"]
mod policies;

struct Counter;
#[global_allocator]
static ALLOCATOR: Counter = Counter;
static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn add(bytes: usize) {
    ALLOCS.fetch_add(1, Relaxed);
    let current = LIVE.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(current, Relaxed);
}

// SAFETY: Every request is forwarded unchanged to System. The counters
// only use atomics and cannot allocate recursively.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && COUNTING.load(Relaxed) {
            add(layout.size());
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNTING.load(Relaxed) {
            LIVE.fetch_sub(layout.size(), Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, old: Layout, size: usize) -> *mut u8 {
        let ptr = unsafe { System.realloc(ptr, old, size) };
        if !ptr.is_null() && COUNTING.load(Relaxed) {
            LIVE.fetch_sub(old.size(), Relaxed);
            add(size);
        }
        ptr
    }
}

fn measure<T>(label: &str, n: usize, run: impl Fn() -> T) {
    let mut held = Vec::with_capacity(n);
    for _ in 0..100 {
        black_box(run());
    }
    ALLOCS.store(0, Relaxed);
    LIVE.store(0, Relaxed);
    PEAK.store(0, Relaxed);
    COUNTING.store(true, Relaxed);
    for _ in 0..n {
        held.push(black_box(run()));
    }
    let allocations = ALLOCS.load(Relaxed);
    let live = LIVE.load(Relaxed);
    let peak = PEAK.load(Relaxed);
    held.clear();
    COUNTING.store(false, Relaxed);
    let released = LIVE.load(Relaxed);
    assert_eq!(released, 0, "unreleased bytes in {label}");
    let mut samples = [0.; 7];
    for elapsed in &mut samples {
        let start = Instant::now();
        for _ in 0..n {
            held.push(black_box(run()));
        }
        *elapsed = start.elapsed().as_secs_f64() * 1e9 / n as f64;
        held.clear();
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{label} alloc={:.2} live_B={:.2} peak_B={peak} released_B={released} median_ns={:.2}",
        allocations as f64 / n as f64,
        live as f64 / n as f64,
        samples[3]
    );
}

fn main() {
    assert_eq!(TensorAllocator.name(), "default");
    #[cfg(feature = "autograd")]
    if std::env::var_os("RIVET_BENCH_POLICIES").is_some() {
        policies::run();
        return;
    }
    let n = 10000;
    let x = Tensor::ones([4, 4], DType::F32, &Device::Cpu).unwrap();
    let y = Tensor::ones([4, 4], DType::F32, &Device::Cpu).unwrap();
    let w = Tensor::ones(4, DType::F32, &Device::Cpu).unwrap();
    let b = Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap();
    let constant = y.clone();
    let tracked = std::env::var_os("RIVET_BENCH_TRACK").is_some();
    #[cfg(not(feature = "autograd"))]
    assert!(!tracked);
    #[cfg(feature = "autograd")]
    let (x, y, w, b) = {
        println!(
            "node, rule, edges, snapshot = {:?}",
            rivet_core::bench::GRAPH_METADATA_BYTES
        );
        if tracked {
            (
                x.require_grad().unwrap(),
                y.require_grad().unwrap(),
                w.require_grad().unwrap(),
                b.require_grad().unwrap(),
            )
        } else {
            (x, y, w, b)
        }
    };
    println!(
        "n={n} tracked={tracked} metadata={}",
        rivet_core::bench::TENSOR_METADATA_BYTES
    );
    measure("transpose", n, || x.transpose(0, 1).unwrap());
    measure("sin", n, || x.sin().unwrap());
    measure("add", n, || x.add(&y).unwrap());
    measure("mul", n, || x.mul(&y).unwrap());
    measure("mul_constant", n, || x.mul(&constant).unwrap());
    measure("square", n, || x.square().unwrap());
    measure("layer_norm", n, || {
        x.layer_norm(&[4], Some(&w), Some(&b), 1e-5).unwrap()
    });
    measure("cat8", n, || Tensor::cat(&[&x; 8], 0).unwrap());
    #[cfg(feature = "autograd")]
    if tracked {
        measure("snapshot_2d", n, || {
            rivet_core::bench::snapshot(&x).unwrap()
        });
        measure("snapshot_1d", n, || {
            rivet_core::bench::snapshot(&w).unwrap()
        });
        // Pair the same two gradients with and without a live alias.
        // Only the uniquely owned contribution can donate its buffer.
        for (name, shared) in [("accumulate_shared", true), ("accumulate_owned", false)] {
            measure(name, n, || {
                let mut gradients = rivet_core::autograd::Gradients::new();
                gradients.accumulate(&x, constant.clone()).unwrap();
                let delta = constant.square().unwrap();
                let alias = shared.then(|| delta.clone());
                gradients.accumulate(&x, delta).unwrap();
                drop(black_box(alias));
                gradients.remove(&x).unwrap()
            });
        }
    }
}
