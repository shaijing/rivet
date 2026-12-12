//! Untracked CPU inference. Run one process per feature configuration.
//! See docs/autograd-baseline.md for the reference workload and environment.
use criterion::{Criterion, criterion_group, criterion_main};
use rivet_core::{DType, Device, Tensor, TensorAllocator, bench::TENSOR_METADATA_BYTES};
use std::time::Duration;

mod support;

fn baseline(c: &mut Criterion) {
    assert_eq!(
        TensorAllocator.name(),
        "default",
        "the counter requires the global allocator"
    );
    let x = Tensor::ones([4, 4], DType::F32, &Device::Cpu).unwrap();
    let y = Tensor::full(2f32, [4, 4], &Device::Cpu).unwrap();
    eprintln!(
        "Tensor handle={} bytes, inline Tensor_={} bytes",
        size_of::<Tensor>(),
        TENSOR_METADATA_BYTES
    );

    // Run before Criterion's statistical analysis. Hold all views until the
    // sample is taken so that changes in per-node memory are visible.
    #[cfg(target_os = "linux")]
    {
        fn memory(label: &str) {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            for line in status
                .lines()
                .filter(|s| s.starts_with("VmHWM:") || s.starts_with("VmRSS:"))
            {
                eprintln!("{label} {line}");
            }
        }
        memory("start");
        let views: Vec<_> = (0..100_000).map(|_| x.transpose(0, 1).unwrap()).collect();
        memory("100k_views");
        drop(std::hint::black_box(views));
    }

    let mut group = c.benchmark_group("untracked_f32_4x4");
    macro_rules! case {
        ($name:literal, $inputs:expr, $expr:expr) => {{
            let run = || $expr.unwrap();
            support::report($name, $inputs, false, &run);
            group.bench_function($name, |b| b.iter(run));
        }};
    }
    case!("add", &[&x, &y], x.add(&y));
    case!("mul", &[&x, &y], x.mul(&y));
    case!("transpose", &[&x], x.transpose(0, 1));
    case!("narrow", &[&x], x.narrow(0, 1, 2));
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_secs(1)).sample_size(40);
    targets = baseline
}
criterion_main!(benches);
