//! Run both actual Rivet kernels in one process with identical aligned inputs
//! and output allocation. Fix both libraries' thread counts for a fair run:
//! `RAYON_NUM_THREADS=1 FLEXIBLAS=OPENBLAS-SERIAL OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 cargo bench -j 12 -p rivet-core-bench --bench matmul_backends --features bench-internals`
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rivet_core::bench::MatmulCase;
use rivet_core::{DType, Device, Layout, Tensor};
use std::hint::black_box;
use std::time::Duration;

fn matmul_backends(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("matmul_backends");
    for (m, k, n) in [
        (32, 32, 32),
        (128, 128, 128),
        (512, 512, 512),
        (1024, 1024, 1024),
        (64, 1024, 256),
        (1024, 64, 256),
        (512, 512, 1),
    ] {
        let shape = format!("{m}x{k}x{n}");
        let case = MatmulCase::new(m, k, n).unwrap();
        bench_case(&mut group, case, &shape, m, k, n);
    }
    for (tag, (lhs_row, lhs_col), (rhs_row, rhs_col)) in [
        ("offset", (129, 1), (71, 1)),
        ("odd-leading", (133, 1), (75, 1)),
        ("two-axis", (259, 2), (145, 2)),
    ] {
        let (m, k, n) = (63, 129, 71);
        let case = MatmulCase::with_layouts(
            Layout::new((m, k).into(), vec![lhs_row, lhs_col], 1).unwrap(),
            Layout::new((k, n).into(), vec![rhs_row, rhs_col], 1).unwrap(),
        )
        .unwrap();
        group.bench_function(BenchmarkId::new("packed-gemm", tag), |bench| {
            bench.iter(|| black_box(black_box(&case).packed_gemm().unwrap()));
        });
        bench_case(&mut group, case, tag, m, k, n);
    }
    group.finish();
}

fn bench_case(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    case: MatmulCase,
    shape: &str,
    m: usize,
    k: usize,
    n: usize,
) {
    // Check every result before timing so performance numbers cannot hide
    // a backend mismatch. These dyadic inputs keep accumulation exact for
    // the benchmark sizes, but tolerate normal backend rounding changes.
    let gemm = case.gemm().unwrap();
    let blas = case.blas().unwrap();
    assert_eq!(gemm.as_ref().len(), blas.as_ref().len());
    for (&reference, &native) in gemm.as_ref().iter().zip(blas.as_ref()) {
        assert!(
            (reference - native).abs() <= 1e-4 + 1e-4 * reference.abs(),
            "backend mismatch at {m}x{k}x{n}: gemm={reference}, blas={native}"
        );
    }
    drop((gemm, blas));

    // Criterion reports conventional 2*m*k*n floating-point operations.
    group.throughput(Throughput::Elements(2 * m as u64 * k as u64 * n as u64));
    group.bench_function(BenchmarkId::new("gemm", shape), |bench| {
        bench.iter(|| black_box(black_box(&case).gemm().unwrap()));
    });
    group.bench_function(BenchmarkId::new("blas", shape), |bench| {
        bench.iter(|| black_box(black_box(&case).blas().unwrap()));
    });
}

fn half_products(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("half_matmul");
    for (m, k, n) in [(128, 128, 128), (128, 768, 128)] {
        let a = Tensor::full(0.125f32, (m, k), &Device::Cpu).unwrap();
        let b = Tensor::full(0.5f32, (k, n), &Device::Cpu).unwrap();
        for dtype in [DType::F16, DType::BF16] {
            let lhs = a.to_dtype(dtype).unwrap();
            let rhs = b.to_dtype(dtype).unwrap();
            let promoted = || {
                lhs.to_dtype(DType::F32)
                    .unwrap()
                    .matmul(&rhs.to_dtype(DType::F32).unwrap())
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            assert_eq!(
                lhs.matmul(&rhs)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap(),
                promoted()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap(),
            );
            let shape = format!("{dtype:?}/{m}x{k}x{n}");
            group.bench_function(BenchmarkId::new("auto", &shape), |bench| {
                bench.iter(|| black_box(black_box(&lhs).matmul(black_box(&rhs)).unwrap()));
            });
            group.bench_function(BenchmarkId::new("promoted", &shape), |bench| {
                bench.iter(|| black_box(promoted()));
            });
        }
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_secs(1))
        .sample_size(20);
    targets = matmul_backends, half_products
}
criterion_main!(benches);
