//! Run with cargo bench -p rivet-core --features bench-internals --bench pliron_snapshot.
use rivet_core::{
    DType, Device, Tensor,
    autograd::{TensorSpec, make_ir},
};
use std::{hint::black_box, time::Instant};

#[allow(dead_code)]
mod support;

fn measure<T>(name: &str, iterations: usize, operation: impl Fn() -> T) {
    for _ in 0..10 {
        black_box(operation());
    }
    let (_, global, tensors) = support::measure_allocations(&operation);
    let mut samples = Vec::new();
    for _ in 0..7 {
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(operation());
        }
        samples.push(start.elapsed().as_nanos() / iterations as u128);
    }
    samples.sort_unstable();
    println!(
        "{name} median_ns={} rust_allocs={} tensor_allocs={}",
        samples[3], global, tensors
    );
}

fn main() -> rivet_core::Result<()> {
    let inputs = [Tensor::ones([128], DType::F32, &Device::Cpu)?];
    let source = make_ir(
        |xs| {
            let a = xs[0].square()?;
            Ok(vec![a.add(&a.sin()?)?.sum_all()?])
        },
        &[TensorSpec::of(&inputs[0])],
    )?;
    measure("freeze", 300, || source.freeze(false).unwrap());
    let frozen = source.freeze(false)?;
    drop(source);
    measure("run", 10000, || frozen.run(&inputs).unwrap());
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(peak) = status.lines().find(|line| line.starts_with("VmHWM:"))
    {
        println!("{peak}");
    }
    Ok(())
}
