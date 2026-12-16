//! Internal helpers for bound tensor methods. Iterator and callback arguments
//! are constructed by the method after validating its public parameters.
use super::{
    super::kernels::{advanced, contractions, masks, padding},
    native_input, native_output,
};
use crate::tensor::ops::{Order, Outputs, Tolerance};
use crate::{
    CpuStorage, ExactOutput, Layout, PadMode, Result, Shape, Storage, Tensor, TensorElement,
};

fn parts(x: &Tensor) -> (&CpuStorage, &Layout) {
    let input = native_input(x);
    (input.storage, input.layout)
}

pub(crate) fn coordinate(data: &Storage, offset: usize) -> Result<i64> {
    match data {
        Storage::Cpu(s) => advanced::coordinate(s.as_ref(), offset),
    }
}

pub(crate) fn select(
    x: &Tensor,
    offsets: impl ExactSizeIterator<Item = Result<usize>>,
    shape: Shape,
) -> Result<Tensor> {
    native_output((advanced::select(native_input(x).storage, offsets)?, shape))
}

pub(crate) fn update(
    x: &Tensor,
    offsets: impl Iterator<Item = Result<usize>>,
    source: &Tensor,
    add: bool,
) -> Result<Tensor> {
    let (a, l) = parts(x);
    let (b, r) = parts(source);
    native_output((
        advanced::update(a, l, offsets, b, r, add)?,
        x.shape().clone(),
    ))
}

pub(crate) fn feature_norm(
    x: &Tensor,
    width: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
    center: bool,
) -> Result<Tensor> {
    let output = contractions::feature_norm(
        parts(x),
        width,
        weight.map(parts),
        bias.map(parts),
        eps,
        center,
    )?;
    native_output((output, x.shape().clone()))
}

pub(crate) fn pad(
    x: &Tensor,
    shape: Shape,
    widths: &[(usize, usize)],
    mode: PadMode,
) -> Result<Tensor> {
    let (a, l) = parts(x);
    native_output((a.pad_boundary(l, &shape, widths, mode)?, shape))
}

pub(crate) fn pad_constant<T: TensorElement>(
    x: &Tensor,
    shape: Shape,
    widths: &[(usize, usize)],
    value: T,
) -> Result<Tensor> {
    let (a, l) = parts(x);
    native_output((
        padding::pad_constant(T::cpu_storage_as_slice(a)?, l, &shape, widths, value)?,
        shape,
    ))
}

pub(crate) fn order(
    x: &Tensor,
    dim: usize,
    op: Order,
    outputs: Outputs,
    shape: Shape,
) -> Result<(Tensor, Option<Tensor>)> {
    let (a, l) = parts(x);
    let (primary, indices) = a.order(l, dim, op, outputs, shape.checked_elem_count()?)?;
    let indices = indices
        .map(|i| native_output((i, shape.clone())))
        .transpose()?;
    Ok((native_output((primary, shape))?, indices))
}

pub(crate) fn argsort_last_dim(x: &Tensor, descending: bool) -> Result<Tensor> {
    let (a, l) = parts(x);
    native_output((a.argsort_last_dim(l, descending)?, x.shape().clone()))
}

pub(crate) fn classify(x: &Tensor, predicate: impl Fn(f64) -> bool) -> Result<Tensor> {
    let (a, l) = parts(x);
    native_output((masks::classify(a, l, predicate)?, x.shape().clone()))
}

pub(crate) fn contains_nan(x: &Tensor) -> bool {
    let (a, l) = parts(x);
    masks::contains_nan(a, l)
}

pub(crate) fn nan_to_num(
    x: &Tensor,
    nan: f64,
    posinf: Option<f64>,
    neginf: Option<f64>,
) -> Result<Tensor> {
    let (a, l) = parts(x);
    native_output((
        masks::nan_to_num(a, l, nan, posinf, neginf)?,
        x.shape().clone(),
    ))
}

pub(crate) fn logical(x: &Tensor, y: &Tensor, op: impl Fn(bool, bool) -> bool) -> Result<Tensor> {
    native_output((masks::logical(parts(x), parts(y), op)?, x.shape().clone()))
}

pub(crate) fn reduce_truth(
    x: &Tensor,
    dim: Option<usize>,
    all: bool,
    shape: Shape,
) -> Result<Tensor> {
    let (a, l) = parts(x);
    native_output((masks::reduce_truth(a, l, dim, all, &shape)?, shape))
}

pub(crate) fn mask_select(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let values = masks::mask_select(parts(x), parts(y))?;
    let shape = Shape::from(values.len());
    native_output((values, shape))
}

pub(crate) fn argwhere(x: &Tensor) -> Result<Tensor> {
    let (a, l) = parts(x);
    masks::argwhere(a, l).and_then(native_output)
}

pub(crate) fn visit_labels(
    x: &Tensor,
    classes: usize,
    ignore: Option<i64>,
    visit: impl FnMut(usize, usize),
) -> Result<()> {
    let (a, l) = parts(x);
    masks::visit_labels(a, l, classes, ignore, visit)
}

pub(crate) fn compare_close(
    x: &Tensor,
    y: &Tensor,
    tol: Tolerance,
    out: Option<&mut ExactOutput<u8>>,
) -> Result<bool> {
    masks::compare_close(parts(x), parts(y), tol, out)
}
