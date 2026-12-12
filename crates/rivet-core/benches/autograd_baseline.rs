//! CPU inference and recording. Run one process per configuration.
//! See docs/autograd-baseline.md for the reference workload and environment.
use criterion::{Criterion, criterion_group, criterion_main};
use rivet_core::{DType, Device, Tensor, TensorAllocator, bench::TENSOR_METADATA_BYTES};
use std::time::Duration;

mod support;

fn memory(label: &str) {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status
            .lines()
            .filter(|s| s.starts_with("VmHWM:") || s.starts_with("VmRSS:"))
        {
            eprintln!("{label} {line}");
        }
    }
}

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

    let tracked = std::env::var_os("RIVET_BENCH_TRACK").is_some();
    #[cfg(not(feature = "autograd"))]
    assert!(!tracked, "recording requires the autograd feature");
    #[cfg(feature = "autograd")]
    let (x, y) = if tracked {
        (x.require_grad().unwrap(), y.require_grad().unwrap())
    } else {
        (x, y)
    };

    // Sample before Criterion allocates its statistical workspaces.
    memory("start");
    if std::env::var_os("RIVET_BENCH_CHAIN").is_some() {
        // One 4x4 leaf, one shared constant, 50k products. Only the
        // constant's storage needs saving for each multiplication.
        let one = Tensor::ones([4, 4], DType::F32, &Device::Cpu).unwrap();
        let mut out = x.clone();
        for _ in 0..50_000 {
            out = out.mul(&one).unwrap();
        }
        memory("50k_products");
        #[cfg(feature = "autograd")]
        if tracked {
            out.sum_all().unwrap().backward().unwrap();
            memory("backward");
            assert_eq!(
                x.grad().unwrap().unwrap().to_vec::<f32>().unwrap(),
                [1.; 16]
            );
            x.zero_grad().unwrap();
        }
        let weak = out.weak_storage();
        drop(out);
        assert!(weak.upgrade().is_none() && one.is_storage_unique());
        memory("released");
        return;
    }
    let views: Vec<_> = (0..100_000).map(|_| x.transpose(0, 1).unwrap()).collect();
    memory("100k_views");
    drop(std::hint::black_box(views));
    memory("released");

    let mut group = c.benchmark_group(if tracked {
        "tracked_f32_4x4"
    } else {
        "untracked_f32_4x4"
    });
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
