//! Strided row selection. Comparisons stay in the input dtype, including I64.
use super::argsort::ArgsortOps;
use crate::HostStorage;
use crate::host_kernels::IntoHostStorageBuffer;
use crate::host_kernels::adapter::{host_output, parts};
use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::tensor::ops::element::ReduceElement;
use crate::tensor::ops::{Order, Outputs};
use crate::{Error, LayoutRef, Result, StridedIndex};

host_kernels! { KERNELS;
    ALL => [
        Argsort: Structured(Forward),
        Sort: Structured(Forward),
        SortWithIndices: Output(Forward),
        TopK: Structured(Forward),
        TopKWithIndices: Output(Forward),
        ArgTopK: Structured(Forward),
        MinWithIndices: Output(Forward),
        MaxWithIndices: Output(Forward),
        Median: Structured(Forward),
        MedianWithIndices: Output(Forward),
        Quantile: Structured(Forward),
        Percentile: Structured(Forward),
        NanMin: Structured(Forward),
        NanMax: Structured(Forward),
        NanSum: Structured(Forward),
        NanMean: Structured(Forward),
        ArgsortLastDim: Structured(Forward),
    ],
}

trait OrderingOps: Sized {
    fn order(
        &self,
        layout: LayoutRef<'_>,
        dim: usize,
        op: Order,
        outputs: Outputs,
        count: usize,
    ) -> Result<(Self, Option<Self>)>;
}

impl OrderingOps for HostStorage {
    fn order(
        &self,
        layout: LayoutRef<'_>,
        dim: usize,
        op: Order,
        outputs: Outputs,
        count: usize,
    ) -> Result<(Self, Option<Self>)> {
        macro_rules! run {
            ($values:expr) => {
                order($values.as_slice(), layout, dim, op, outputs, count)
            };
        }
        match self {
            Self::U8(v) => run!(v),
            Self::U32(v) => run!(v),
            Self::I16(v) => run!(v),
            Self::I32(v) => run!(v),
            Self::I64(v) => run!(v),
            Self::BF16(v) => run!(v),
            Self::F16(v) => run!(v),
            Self::F32(v) => run!(v),
            Self::F64(v) => run!(v),
        }
    }
}

pub(super) use rivet_kernels::ordering::compare;
fn scratch(width: usize) -> Result<Vec<usize>> {
    let mut order = Vec::new();
    order
        .try_reserve_exact(width)
        .map_err(|_| Error::AllocationFailed {
            bytes: width.saturating_mul(size_of::<usize>()),
            alignment: align_of::<usize>(),
        })?;
    order.extend(0..width);
    Ok(order)
}

use rivet_kernels::ordering::select_prefix;
fn filled<T: Copy>(count: usize, value: T) -> Result<AlignedBuffer<T>> {
    let mut buffer = AlignedBufferBuilder::new(count)?;
    buffer.extend_repeated(value, count)?;
    buffer.finish().map_err(Into::into)
}

use rivet_kernels::ordering::quantile;
fn extreme<T: ReduceElement>(
    width: usize,
    value: impl Fn(usize) -> T,
    min: bool,
    skip_nan: bool,
) -> (T, usize) {
    let mut best = value(0);
    let mut arg = 0;
    for i in 1..width {
        if !skip_nan && best.is_nan() {
            break;
        }
        let x = value(i);
        if skip_nan && x.is_nan() {
            continue;
        }
        if x.is_nan() || best.is_nan() || if min { x.less(best) } else { x.greater(best) } {
            best = x;
            arg = i;
        }
    }
    (best, arg)
}

fn order<T: ReduceElement + IntoHostStorageBuffer + PartialOrd>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    op: Order,
    outputs: Outputs,
    count: usize,
) -> Result<(HostStorage, Option<HostStorage>)> {
    use Order::*;
    let values = ValidatedValues::new(values, layout)?;
    let mut dims = layout.dims().to_vec();
    let mut strides = layout.stride().to_vec();
    let width = dims.remove(dim);
    let step = strides.remove(dim);
    let bases = StridedIndex::new(&dims, &strides, layout.start_offset());

    // Sorted values (if requested) and original positions are written into
    // their final row-major buffers. Each lane owns one column of the output.
    if let Select {
        k,
        descending,
        sorted,
    } = op
    {
        let mut data = (!matches!(outputs, Outputs::Indices))
            .then(|| filled(count, T::zero()))
            .transpose()?;
        let mut indices = (!matches!(outputs, Outputs::Values))
            .then(|| filled(count, 0i64))
            .transpose()?;
        if count != 0 {
            let inner = dims[dim..].iter().product::<usize>();
            // Very small prefixes use O(k) storage. Near full width, linear
            // partitioning avoids maintaining a large heap.
            let candidates = if step == 0 { k } else { width };
            let mut positions = scratch(if k <= candidates / 8 { k } else { candidates })?;
            for (lane, base) in bases.enumerate() {
                let value = |i: usize| values.read(base + i * step);
                let cmp = |&i: &usize, &j: &usize| {
                    compare(value(i), value(j), descending).then(i.cmp(&j))
                };
                let chosen = select_prefix(&mut positions, candidates, k, cmp);
                if sorted {
                    chosen.sort_unstable_by(cmp);
                } else {
                    chosen.sort_unstable();
                }
                let start = (lane / inner) * k * inner + lane % inner;
                for (j, &i) in chosen.iter().enumerate() {
                    let dst = start + j * inner;
                    if let Some(data) = &mut data {
                        data.as_mut_slice()[dst] = value(i);
                    }
                    if let Some(indices) = &mut indices {
                        indices.as_mut_slice()[dst] = i as i64;
                    }
                }
            }
        }
        let indices = indices.map(HostStorage::I64);
        return Ok(match data {
            Some(data) => (T::into_host_storage_buffer(data), indices),
            None => (indices.expect("indices requested"), None),
        });
    }

    // Select by original index in a reusable lane workspace. A broadcast
    // axis needs no workspace even when its logical length is very large.
    let mut positions = if count != 0 && step != 0 && matches!(op, Median | Quantile(_)) {
        scratch(width)?
    } else {
        Vec::new()
    };
    if let Quantile(q) = op {
        let mut output = AlignedBufferBuilder::new(count)?;
        for base in bases {
            let value = |i: usize| values.read(base + i * step);
            output.write_next(quantile(&mut positions, value, q))?;
        }
        return Ok((HostStorage::F64(output.finish()?), None));
    }
    let mut result = AlignedBufferBuilder::new(count)?;
    let mut indices = matches!(outputs, Outputs::Both)
        .then(|| AlignedBufferBuilder::new(count))
        .transpose()?;
    if width == 0 {
        // The tensor layer rejects all other empty reductions. Avoid deriving
        // any storage offset from an empty input.
        let fill = if matches!(op, NanMean) {
            T::from_f64(f64::NAN)
        } else {
            T::zero()
        };
        result.extend_repeated(fill, count)?;
        return Ok((T::into_host_storage_buffer(result.finish()?), None));
    }
    for base in bases {
        let value = |i: usize| values.read(base + i * step);
        let (y, index) = match op {
            Extreme { min } | NanExtreme { min } => {
                let visits = if step == 0 { 1 } else { width };
                extreme(visits, value, min, matches!(op, NanExtreme { .. }))
            }
            Median => {
                let mid = (width - 1) / 2;
                let i = if step == 0 {
                    if value(0).is_nan() { 0 } else { mid }
                } else if let Some(i) = (0..width).find(|&i| value(i).is_nan()) {
                    i
                } else {
                    *positions
                        .select_nth_unstable_by(mid, |&a, &b| {
                            compare(value(a), value(b), false).then(a.cmp(&b))
                        })
                        .1
                };
                (value(i), i)
            }
            NanSum | NanMean if step == 0 => {
                let x = value(0);
                let y = match op {
                    NanMean => x,
                    _ if x.is_nan() => T::zero(),
                    _ => T::from_f64(x.to_f64() * width as f64),
                };
                (y, 0)
            }
            NanSum | NanMean => {
                let mut sum = 0.0;
                let mut valid = 0usize;
                for i in 0..width {
                    let x = value(i);
                    if !x.is_nan() {
                        sum += x.to_f64();
                        valid += 1;
                    }
                }
                let result = if matches!(op, NanMean) {
                    sum / valid as f64
                } else {
                    sum
                };
                (T::from_f64(result), 0)
            }
            _ => unreachable!("selection and quantiles return above"),
        };
        result.write_next(y)?;
        if let Some(indices) = &mut indices {
            indices
                .write_next(i64::try_from(index).map_err(|_| Error::ShapeElementCountOverflow)?)?;
        }
    }
    Ok((
        T::into_host_storage_buffer(result.finish()?),
        indices
            .map(|i| i.finish().map(HostStorage::I64))
            .transpose()?,
    ))
}

host_kernels!(@bind internal_kernel OrderRows (x, dim, op, outputs, shape) {
    let (a, l) = parts(x)?;
    let (primary, indices) = a.order(l, dim, op, outputs, shape.checked_elem_count()?)?;
    let indices = indices
        .map(|i| host_output((i, shape.clone())))
        .transpose()?;
    Ok((host_output((primary, shape))?, indices))
});

host_kernels!(@bind internal_kernel ArgsortLastDim (x, descending) {
    let (a, l) = parts(x)?;
    host_output((a.argsort_last_dim(l, descending)?, x.shape().clone()))
});
