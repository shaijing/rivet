//! Compare direct exact-size compaction with one pass into a growable Vec.
//! Inputs are shared across candidates and excluded from the timed loop.
use criterion::{Criterion, criterion_group, criterion_main};
use rivet_core::host_kernels::HostElement;
use rivet_core::{Device, Result, Tensor};
use std::hint::black_box;
use std::time::Duration;
mod support;

fn growing(input: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let mut output = Vec::new();
    input.with_host_storage(|values, layout| {
        let data = f32::host_storage_ref_as_slice(values)?;
        mask.with_host_storage(|mask_values, mask_layout| {
            let flags = u8::host_storage_ref_as_slice(mask_values)?;
            if let (Some((a, b)), Some((c, d))) = (
                layout.contiguous_offsets(),
                mask_layout.contiguous_offsets(),
            ) {
                for (&value, &flag) in data[a..b].iter().zip(&flags[c..d]) {
                    if flag != 0 {
                        output.push(value);
                    }
                }
            } else {
                for (i, j) in layout.strided_index().zip(mask_layout.strided_index()) {
                    if flags[j] != 0 {
                        output.push(data[i]);
                    }
                }
            }
            Ok(())
        })
    })?;
    let count = output.len();
    Tensor::from_vec(output, count, input.device())
}

fn compact(c: &mut Criterion) {
    let mut group = c.benchmark_group("mask_select");
    let cpu = &Device::Cpu;
    let dense = Tensor::arange(0i32, 65536, cpu)
        .unwrap()
        .to_dtype(rivet_core::DType::F32)
        .unwrap()
        .reshape([256, 256])
        .unwrap();
    for period in [1, 2, 32] {
        let flags = Tensor::from_exact_iter(
            (0usize..65536).map(|i| u8::from(i.is_multiple_of(period))),
            [256, 256],
            cpu,
        )
        .unwrap();
        for (layout, input, mask) in [
            ("dense", dense.clone(), flags.clone()),
            ("transpose", dense.t().unwrap(), flags.t().unwrap()),
        ] {
            let exact = || input.mask_select(&mask).unwrap();
            let grow = || growing(&input, &mask).unwrap();
            assert_eq!(
                exact().to_vec::<f32>().unwrap(),
                grow().to_vec::<f32>().unwrap()
            );
            let id = format!("{layout}/1_in_{period}");
            support::report(&format!("{id}/exact"), &[&input, &mask], true, &exact);
            support::report(&format!("{id}/grow"), &[&input, &mask], true, &grow);
            group.bench_function(format!("{id}/exact"), |b| b.iter(|| black_box(exact())));
            group.bench_function(format!("{id}/grow"), |b| b.iter(|| black_box(grow())));
        }
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(Duration::from_millis(60)).measurement_time(Duration::from_millis(140)).sample_size(10);
    targets = compact
}
criterion_main!(benches);
