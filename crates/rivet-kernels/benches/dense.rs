use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};

use rivet_kernels::{
    arithmetic, mask,
    ordering::{self, Selection},
    stats,
};

fn dense(c: &mut Criterion) {
    let mut group = c.benchmark_group("dense");
    for n in [4096usize, 1 << 20] {
        group.throughput(Throughput::Elements(n as u64));
        let input: Vec<i32> = (0..n)
            .map(|i| (i as i32).wrapping_mul(2654435761u32 as i32))
            .collect();
        let mut out = vec![0; n];
        group.bench_function(format!("affine/{n}"), |b| {
            b.iter(|| arithmetic::affine(black_box(&input), 3, 5, black_box(&mut out)))
        });
        group.bench_function(format!("affine_serial/{n}"), |b| {
            b.iter(|| {
                for (&v, y) in black_box(&input).iter().zip(black_box(&mut out)) {
                    *y = v.wrapping_mul(3).wrapping_add(5);
                }
            })
        });
        let flags: Vec<u8> = input.iter().map(|v| u8::from(*v > 0)).collect();
        let count = flags.iter().filter(|&&v| v != 0).count();
        group.bench_function(format!("compact/{n}"), |b| {
            b.iter(|| black_box(mask::compact(&input, &flags, &mut out[..count])))
        });
        group.bench_function(format!("compact_scalar/{n}"), |b| {
            b.iter(|| {
                let mut dst = black_box(&mut out[..count]).iter_mut();
                for (&v, &flag) in black_box(&input).iter().zip(black_box(&flags)) {
                    if flag != 0 {
                        let Some(slot) = dst.next() else { return false };
                        *slot = v;
                    }
                }
                dst.len() == 0
            })
        });
        let mut scratch = rivet_kernels::Workspace::new();
        group.bench_function(format!("top8/{n}"), |b| {
            b.iter(|| {
                ordering::select(
                    &input,
                    256,
                    1,
                    Selection::Prefix {
                        k: 8,
                        descending: true,
                        sorted: true,
                    },
                    Some(&mut out[..n / 32]),
                    None,
                    &mut scratch,
                )
            })
        });
        group.bench_function(format!("variance/{n}"), |b| {
            b.iter(|| {
                stats::reduce(
                    &input,
                    &[n / 256, 256],
                    &[1],
                    Some((1, false)),
                    &mut out[..n / 256],
                    None,
                )
            })
        });
    }
    group.finish();
}
criterion_group!(benches, dense, layouts);
criterion_main!(benches);

fn layouts(c: &mut Criterion) {
    use rivet_kernels::buffer::{BufferMut, StridedBufferRef, StridedLayoutRef};
    let mut group = c.benchmark_group("layouts");
    let values: Vec<_> = (0..4096).map(|i| (i % 43) as f32).collect();
    let x = StridedBufferRef::new(
        &values,
        StridedLayoutRef::new(&[64, 64], &[1, 64], 0).unwrap(),
    )
    .unwrap();
    let mut out = vec![0f32; 4096];
    group.bench_function("strided_transpose", |b| {
        b.iter(|| {
            x.copy_to(BufferMut::new(black_box(&mut out), &[64, 64]).unwrap())
                .unwrap()
        })
    });
    let mut workspace = rivet_kernels::Workspace::filled(64, 0usize).unwrap();
    let mut medians = [0.; 64];
    group.bench_function("median_reuse", |b| {
        b.iter(|| {
            ordering::quantiles(
                black_box(&values),
                64,
                1,
                0.5,
                black_box(&mut medians),
                &mut workspace,
            )
        })
    });
    #[cfg(feature = "rivet-blas-sys")]
    group.bench_function("matmul_transposed", |b| {
        b.iter(|| {
            use rivet_kernels::linalg::Blas;
            f32::matmul_into(
                BufferMut::new(black_box(&mut out), &[64, 64]).unwrap(),
                x,
                x,
                1.,
                0.,
            )
            .unwrap()
        })
    });
    group.finish();
}
