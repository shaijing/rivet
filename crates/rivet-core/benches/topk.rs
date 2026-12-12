//! Select a small prefix versus sorting the entire axis then narrowing.
use criterion::{Criterion, criterion_group, criterion_main};
use rivet_core::{Device, Tensor};
use std::hint::black_box;
use std::time::Duration;
mod support;

fn topk(c: &mut Criterion) {
    let mut group = c.benchmark_group("topk");
    let mut state = 20261212u32;
    let input = Tensor::from_exact_iter(
        (0..32 * 4096).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) % 1000) as f32
        }),
        [32, 4096],
        &Device::Cpu,
    )
    .unwrap();
    for (name, x) in [
        ("dense", input.clone()),
        ("strided", input.reshape([4096, 32]).unwrap().t().unwrap()),
    ] {
        let full = || x.sort(1, true).unwrap();
        support::report(&format!("topk/{name}/sort"), &[&x], true, &full);
        group.bench_function(format!("{name}/sort"), |b| b.iter(|| black_box(full())));
        for k in [1, 8, 64] {
            let run = || x.topk(k, 1, true, true).unwrap();
            let expected = full().narrow(1, 0, k).unwrap();
            assert_eq!(
                run().to_vec::<f32>().unwrap(),
                expected.to_vec::<f32>().unwrap()
            );
            let id = format!("{name}/k{k}");
            support::report(&id, &[&x], true, &run);
            group.bench_function(id, |b| b.iter(|| black_box(run())));
        }
    }
    group.finish();
}
criterion_group! {
    name=benches;
    config=Criterion::default().warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_millis(350)).sample_size(10);
    targets=topk
}
criterion_main!(benches);
