//! Compare revisions with identical BLAS/Rayon thread counts. Allocation
//! counts include Rust allocations only, not allocations inside native BLAS.

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

use rivet_core::{DType, Device, Tensor};

mod support;

fn batches(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_matmul");
    for (count, size) in [(512, 8), (128, 32), (4, 256)] {
        for layout in [
            "dense",
            "broadcast",
            "transpose",
            "strided",
            "irregular",
            "partial-broadcast",
        ] {
            let a = Tensor::ones((count, size, size), DType::F32, &Device::Cpu).unwrap();
            let b = match layout {
                "broadcast" => Tensor::ones((1, size, size), DType::F32, &Device::Cpu).unwrap(),
                "transpose" => a.transpose(1, 2).unwrap(),
                "strided" => Tensor::ones((count, size, size * 2), DType::F32, &Device::Cpu)
                    .unwrap()
                    .narrow(2, 0, size)
                    .unwrap(),
                // Interleaved batches cannot be flattened to a constant stride.
                "irregular" => Tensor::ones((count / 2, 2, size, size), DType::F32, &Device::Cpu)
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap(),
                "partial-broadcast" => {
                    Tensor::ones((count / 2, 1, size, size), DType::F32, &Device::Cpu).unwrap()
                }
                _ => a.clone(),
            };
            let a = match layout {
                "irregular" => a.reshape((2, count / 2, size, size)).unwrap(),
                "partial-broadcast" => a.reshape((count / 2, 2, size, size)).unwrap(),
                _ => a,
            };
            let add = Tensor::ones(a.dims().to_vec(), DType::F32, &Device::Cpu).unwrap();
            let reduce = Tensor::ones((size, size), DType::F32, &Device::Cpu).unwrap();
            for op in ["matmul", "baddbmm", "addbmm"] {
                let run = || match op {
                    "matmul" => a.broadcast_matmul(&b).unwrap(),
                    "baddbmm" => add.baddbmm(&a, &b, 0.5, 2.0).unwrap(),
                    _ => reduce.addbmm(&a, &b, 0.5, 2.0).unwrap(),
                };
                let result = run();
                let expected = match op {
                    "matmul" => size as f32,
                    "baddbmm" => size as f32 * 0.5 + 2.0,
                    _ => (count * size) as f32 * 0.5 + 2.0,
                };
                assert!(
                    result
                        .to_vec::<f32>()
                        .unwrap()
                        .iter()
                        .all(|v| *v == expected)
                );
                let id = format!("{op}/{layout}/{count}x{size}");
                support::report(&id, &[&a, &b], false, &run);
                group.bench_function(BenchmarkId::from_parameter(id), |bench| {
                    bench.iter(|| black_box(run()));
                });
            }
        }
    }
    for (dtype, k) in [
        (DType::F16, 32),
        (DType::F16, 513),
        (DType::BF16, 32),
        (DType::F32, 0),
    ] {
        let a = Tensor::ones([8, 1, 8, k], dtype, &Device::Cpu).unwrap();
        let b = Tensor::ones([1, 4, k, 8], dtype, &Device::Cpu).unwrap();
        let run = || a.broadcast_matmul(&b).unwrap();
        let id = format!("matmul/multi-axis/{dtype:?}-k{k}");
        assert_eq!(run().dims(), &[8, 4, 8, 8]);
        support::report(&id, &[&a, &b], false, &run);
        group.bench_function(id, |bench| bench.iter(|| black_box(run())));
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_millis(250))
        .sample_size(10);
    targets = batches
}
criterion_main!(benches);
