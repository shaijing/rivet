//! Resident f32 [M,K] @ [K,N] using the public eager API on all four devices.
//! From the workspace root:
//! source crates/rivet-xla/cuda-env.sh
//! cargo bench -j 12 -p rivet-core --bench matmul_devices --features cuda,xla-cuda-13
use criterion::{
    BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group, criterion_main,
};
use rivet_core::{Device, Tensor};
use std::cell::LazyCell;
use std::hint::black_box;
use std::time::{Duration, Instant};

const SHAPES: [(usize, usize, usize); 5] = [
    (64, 64, 64),
    (256, 256, 256),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (128, 768, 3072),
];

fn matrix(rows: usize, cols: usize, mut seed: u32) -> Tensor {
    // Small dyadic values keep the inputs exact even with TF32 operands.
    let data = (0..rows * cols)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 27) as f32 - 16.) / 16.
        })
        .collect();
    Tensor::from_vec(data, (rows, cols), &Device::Cpu).unwrap()
}

fn matmul_devices(c: &mut Criterion) {
    let backends = [
        ("native_cpu", Device::Cpu),
        ("cubecl_cuda", Device::Cuda(0)),
        ("xla_cpu", Device::xla_cpu()),
        ("xla_cuda", Device::xla_cuda(0)),
    ];
    for (mode, depth) in [("latency", 1), ("queued", 16)] {
        let mut group = c.benchmark_group(format!("matmul_f32/{mode}"));
        group.sampling_mode(SamplingMode::Flat);
        for (m, k, n) in SHAPES {
            let shape = format!("{m}x{k}x{n}");
            let a = matrix(m, k, 17);
            let b = matrix(k, n, 43);
            let expected = a.matmul(&b).unwrap().to_vec::<f32>().unwrap();
            group.throughput(Throughput::Elements(2 * (m * k * n) as u64));
            for (name, device) in &backends {
                // Criterion calls the benchmark closure repeatedly. Prepare only
                // once and avoid initializing backends excluded by the CLI filter.
                let inputs = LazyCell::new(|| {
                    let lhs = a.to_device(device).unwrap();
                    let rhs = b.to_device(device).unwrap();

                    // Warm the primitive/compiler caches and verify the entire result.
                    let output = lhs.matmul(&rhs).unwrap();
                    assert_eq!(output.device(), device);
                    assert_eq!(output.dims(), &[m, n]);
                    let actual = output.cpu().unwrap().to_vec::<f32>().unwrap();
                    assert_eq!(actual.len(), expected.len());
                    for (i, (&x, &y)) in actual.iter().zip(&expected).enumerate() {
                        assert_eq!(x, y, "{name} {shape} at index {i}");
                    }
                    drop((actual, output));
                    device.synchronize().unwrap();

                    (lhs, rhs)
                });

                group.bench_function(BenchmarkId::new(*name, &shape), |bench| {
                    let (lhs, rhs) = &*inputs;
                    // Each iteration completes a full queue. Normalize wall time to
                    // one product so Criterion reports the same units in both modes.
                    bench.iter_custom(|iterations| {
                        let mut pending = Vec::with_capacity(depth);
                        let start = Instant::now();
                        for _ in 0..iterations {
                            for _ in 0..depth {
                                pending.push(black_box(lhs).matmul(black_box(rhs)).unwrap());
                            }
                            device.synchronize().unwrap();
                            black_box(&pending);
                            pending.clear();
                        }
                        start.elapsed() / depth as u32
                    });
                });
            }
        }
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(250))
        .measurement_time(Duration::from_secs(1))
        .sample_size(15);
    targets = matmul_devices
}
criterion_main!(benches);
