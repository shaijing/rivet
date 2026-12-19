//! Warm static CPU primitives, excluding compilation, upload and download.
//! cargo bench -p rivet-core -j 12 --features xla --bench xla_eager
//! Allocation counts cover Rust only. PJRT plugin allocations are external.
mod support;

use rivet_core::{Device, Tensor, backend::xla::primitive_cache_info};
use std::{hint::black_box, time::Instant};

fn measure(name: &str, inputs: &[&Tensor], run: impl Fn() -> Tensor) {
    const CALLS: usize = 10_000;
    support::report(name, inputs, false, &run);
    let before = primitive_cache_info();
    let mut samples = [0; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..CALLS {
            black_box(run()).block_until_ready().unwrap();
        }
        *sample = start.elapsed().as_nanos() / CALLS as u128;
    }
    let after = primitive_cache_info();
    assert_eq!(after.misses, before.misses);
    assert_eq!(after.hits - before.hits, CALLS * samples.len());
    samples.sort_unstable();
    println!("{name} median_ns={}", samples[samples.len() / 2]);
}

fn main() {
    rivet_pjrt::PjrtClient::set_cpu_async_dispatch(false).unwrap();
    let x = Tensor::from_slice(&[1f32; 4], (2, 2), &Device::xla_cpu()).unwrap();
    x.block_until_ready().unwrap();
    measure("square", &[&x], || x.square().unwrap());
    measure("add", &[&x, &x], || x.add(&x).unwrap());
    measure("mean", &[&x], || x.mean(1).unwrap());
}
