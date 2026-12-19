//! Run with the default allocator. Keep construction outside timed loops.

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

use rivet_core::{DType, Device, Tensor, TensorIndex};

mod support;

fn layouts(c: &mut Criterion) {
    let cpu = &Device::Cpu;
    let dense = Tensor::ones([128, 128, 3], DType::F32, cpu).unwrap();
    let crop = Tensor::ones([128, 144, 3], DType::F32, cpu)
        .unwrap()
        .narrow(1, 8, 128)
        .unwrap();
    let scalar = Tensor::full(2f32, (), cpu).unwrap();
    let column = Tensor::ones([128, 1, 1], DType::F32, cpu).unwrap();
    let mask = dense.gt_scalar(0.5f32).unwrap();
    let transpose = dense.permute(&[2, 0, 1]).unwrap();
    let repeated = dense
        .narrow(0, 0, 1)
        .unwrap()
        .broadcast_as(dense.shape())
        .unwrap();
    let empty = dense.narrow(0, 128, 0).unwrap();
    let ids = Tensor::arange(0i32, 64, cpu).unwrap();
    let mut group = c.benchmark_group("tensor_layouts");
    for (name, x) in [
        ("dense", &dense),
        ("crop", &crop),
        ("transpose", &transpose),
        ("broadcast", &repeated),
        ("empty", &empty),
    ] {
        macro_rules! case {
            ($op:literal, $copy:expr, [$($arg:expr),*], $expr:expr) => {{
                let id = format!("{name}/{}", $op);
                let run = || $expr.unwrap();
                support::report(&id, &[x, $($arg),*], $copy, &run);
                group.bench_function(id, |b| b.iter(|| black_box(run())));
            }};
        }
        case!("cat0", true, [x], Tensor::cat(&[x, x], 0));
        case!("cat1", true, [x], Tensor::cat(&[x, x], 1));
        case!("stack0", true, [x], Tensor::stack(&[x, x], 0));
        case!("stack1", true, [x], Tensor::stack(&[x, x], 1));
        if x.elem_count() == 0 {
            continue;
        }
        case!("get", true, [], x.get(1));
        case!(
            "slice",
            true,
            [],
            x.slice(&[
                TensorIndex::Ellipsis,
                TensorIndex::Slice {
                    start: Some(1),
                    stop: None,
                    step: 2
                }
            ])
        );
        case!("copy", true, [], x.force_contiguous());
        case!("abs", false, [], x.abs());
        case!("add", false, [x], x.add(x));
        case!("compare", false, [x], x.gt(x));
        case!("gt_scalar", false, [], x.gt_scalar(0.5f32));
        case!("scalar", false, [&scalar], x.broadcast_add(&scalar));
        if x.shape() == dense.shape() {
            case!("select", true, [&ids], x.index_select(&ids, 0));
            case!("column", false, [&column], x.broadcast_add(&column));
            case!(
                "where",
                false,
                [&mask, &scalar],
                mask.where_cond(x, &scalar)
            );
        }
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(Duration::from_millis(80))
        .measurement_time(Duration::from_millis(180)).sample_size(10);
    targets = layouts
}
criterion_main!(benches);
