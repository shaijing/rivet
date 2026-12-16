use crate::backend::native::kernels::masks;
use crate::ops::attributes::Tolerance;
use crate::{Layout, Result, Shape, Storage};

type Input<'a> = (&'a Storage, &'a Layout);

pub(in crate::tensor) fn classify(
    data: &Storage,
    layout: &Layout,
    predicate: impl Fn(f64) -> bool,
) -> Result<Storage> {
    match data {
        Storage::Cpu(x) => masks::classify(x, layout, predicate).map(Storage::Cpu),
    }
}

pub(in crate::tensor) fn contains_nan(data: &Storage, layout: &Layout) -> bool {
    match data {
        Storage::Cpu(x) => masks::contains_nan(x, layout),
    }
}

pub(in crate::tensor) fn nan_to_num(
    data: &Storage,
    layout: &Layout,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> Result<Storage> {
    match data {
        Storage::Cpu(x) => masks::nan_to_num(x, layout, nan, posinf, neginf).map(Storage::Cpu),
    }
}

pub(in crate::tensor) fn reduce_truth(
    data: &Storage,
    layout: &Layout,
    dim: Option<usize>,
    all: bool,
    shape: &Shape,
) -> Result<Storage> {
    match data {
        Storage::Cpu(x) => masks::reduce_truth(x, layout, dim, all, shape).map(Storage::Cpu),
    }
}

pub(in crate::tensor) fn argwhere(data: &Storage, layout: &Layout) -> Result<(Storage, Shape)> {
    match data {
        Storage::Cpu(x) => masks::argwhere(x, layout).map(|(v, s)| (Storage::Cpu(v), s)),
    }
}

pub(in crate::tensor) fn visit_labels(
    data: &Storage,
    layout: &Layout,
    classes: usize,
    ignore: Option<i64>,
    visit: impl FnMut(usize, usize),
) -> Result<()> {
    match data {
        Storage::Cpu(x) => masks::visit_labels(x, layout, classes, ignore, visit),
    }
}

pub(in crate::tensor) fn logical(
    a: Input<'_>,
    b: Input<'_>,
    op: impl Fn(bool, bool) -> bool,
) -> Result<Storage> {
    match (a.0, b.0) {
        (Storage::Cpu(x), Storage::Cpu(y)) => {
            masks::logical((x, a.1), (y, b.1), op).map(Storage::Cpu)
        }
    }
}

pub(in crate::tensor) fn mask_select(a: Input<'_>, b: Input<'_>) -> Result<Storage> {
    match (a.0, b.0) {
        (Storage::Cpu(x), Storage::Cpu(y)) => {
            masks::mask_select((x, a.1), (y, b.1)).map(Storage::Cpu)
        }
    }
}

pub(in crate::tensor) fn compare_close(
    a: Input<'_>,
    b: Input<'_>,
    tol: Tolerance,
    out: Option<&mut crate::ExactOutput<u8>>,
) -> Result<bool> {
    match (a.0, b.0) {
        (Storage::Cpu(x), Storage::Cpu(y)) => masks::compare_close((x, a.1), (y, b.1), tol, out),
    }
}
