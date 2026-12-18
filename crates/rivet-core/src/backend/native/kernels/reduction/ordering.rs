//! Strided row selection. Comparisons stay in the input dtype, including I64.
use crate::CpuStorage;
use crate::backend::native::IntoCpuStorageBuffer;
use crate::backend::native::adapter::{native_output, parts};
use crate::backend::native::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::tensor::ops::element::ReduceElement;
use crate::tensor::ops::{Order, Outputs};
use crate::{Error, LayoutRef, Result, StridedIndex};
use std::cmp::Ordering;

use crate::OpParams;

cpu_kernels! { KERNELS;
    ALL => [
        Argsort: Structured(sort, argsort),
        Sort: Structured(sort, sort),
        SortWithIndices: Output(sort, sort_with_indices),
        TopK: Structured(top_k, topk),
        TopKWithIndices: Output(top_k, topk_with_indices),
        ArgTopK: Structured(top_k, argtopk),
        MinWithIndices: Output(axis_keep, min_with_indices),
        MaxWithIndices: Output(axis_keep, max_with_indices),
        Median: Structured(axis_keep, median),
        MedianWithIndices: Output(axis_keep, median_with_indices),
        Quantile: Structured(|[x], OpParams::Quantile { q, dim, keepdim }, _shape|
            x.quantile(*q, x.normalize_axis(*dim)?, *keepdim)),
        Percentile: Structured(|[x], OpParams::Percentile { p, dim, keepdim }, _shape|
            x.percentile(*p, x.normalize_axis(*dim)?, *keepdim)),
        NanMin: Structured(axis_keep, nan_min),
        NanMax: Structured(axis_keep, nan_max),
        NanSum: Structured(axis_keep, nan_sum),
        NanMean: Structured(axis_keep, nan_mean),
        ArgsortLastDim: Structured(|[x], OpParams::Descending(descending), _shape|
            x.argsort_last_dim(*descending)),
    ],
}

impl CpuStorage {
    pub(super) fn order(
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

// Only NaNs are unordered for Rivet's numeric dtypes. Keep them last in
// either direction. The caller breaks ties by original position.
#[inline]
pub(super) fn compare<T: PartialOrd>(a: T, b: T, descending: bool) -> Ordering {
    match a.partial_cmp(&b) {
        Some(order) if descending => order.reverse(),
        Some(order) => order,
        None => a
            .partial_cmp(&a)
            .is_none()
            .cmp(&b.partial_cmp(&b).is_none()),
    }
}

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

// Keep the least desirable selected index at the root. The comparator
// includes position, so a later tied candidate never displaces an earlier one.
fn sift_down(heap: &mut [usize], mut parent: usize, cmp: &impl Fn(&usize, &usize) -> Ordering) {
    loop {
        let mut child = 2 * parent + 1;
        if child >= heap.len() {
            return;
        }
        if child + 1 < heap.len() && cmp(&heap[child], &heap[child + 1]).is_lt() {
            child += 1;
        }
        if !cmp(&heap[parent], &heap[child]).is_lt() {
            return;
        }
        heap.swap(child, parent);
        parent = child;
    }
}

fn select_prefix(
    positions: &mut [usize],
    width: usize,
    k: usize,
    cmp: impl Fn(&usize, &usize) -> Ordering,
) -> &mut [usize] {
    if positions.len() < width {
        for (index, slot) in positions.iter_mut().enumerate() {
            *slot = index;
        }
        for parent in (0..k / 2).rev() {
            sift_down(positions, parent, &cmp);
        }
        for index in k..width {
            if cmp(&index, &positions[0]).is_lt() {
                positions[0] = index;
                sift_down(positions, 0, &cmp);
            }
        }
    } else if k < width {
        // The previous row left a permutation of all positions.
        positions.select_nth_unstable_by(k, cmp);
    }
    &mut positions[..k]
}

fn filled<T: Copy>(count: usize, value: T) -> Result<AlignedBuffer<T>> {
    let mut buffer = AlignedBufferBuilder::new(count)?;
    buffer.extend_repeated(value, count)?;
    buffer.finish()
}

// A quantile interpolates between values, so it has no source index.
// Partition once and find the least value on the high side when needed.
fn quantile<T: ReduceElement + PartialOrd>(
    positions: &mut [usize],
    value: impl Fn(usize) -> T,
    q: f64,
) -> f64 {
    let width = positions.len();
    if width == 0 {
        return value(0).to_f64();
    } // Broadcast lane.
    if (0..width).any(|i| value(i).is_nan()) {
        return f64::NAN;
    }
    let rank = q * (width - 1) as f64;
    let lower = (rank as usize).min(width - 1);
    let cmp = |&i: &usize, &j: &usize| compare(value(i), value(j), false);
    let (_, mid, upper) = positions.select_nth_unstable_by(lower, cmp);
    let a = value(*mid).to_f64();
    let weight = rank.fract();
    if weight == 0.0 || upper.is_empty() {
        return a;
    }
    let b = value(*upper.iter().min_by(|a, b| cmp(a, b)).expect("nonempty")).to_f64();
    if a == b {
        a
    } else {
        (1.0 - weight) * a + weight * b
    }
}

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

fn order<T: ReduceElement + IntoCpuStorageBuffer + PartialOrd>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    op: Order,
    outputs: Outputs,
    count: usize,
) -> Result<(CpuStorage, Option<CpuStorage>)> {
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
        let indices = indices.map(CpuStorage::I64);
        return Ok(match data {
            Some(data) => (T::into_cpu_storage_buffer(data), indices),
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
        return Ok((CpuStorage::F64(output.finish()?), None));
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
        return Ok((T::into_cpu_storage_buffer(result.finish()?), None));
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
        T::into_cpu_storage_buffer(result.finish()?),
        indices
            .map(|i| i.finish().map(CpuStorage::I64))
            .transpose()?,
    ))
}

cpu_kernels!(@bind internal_kernel OrderRows (x, dim, op, outputs, shape) {
    let (a, l) = parts(x);
    let (primary, indices) = a.order(l, dim, op, outputs, shape.checked_elem_count()?)?;
    let indices = indices
        .map(|i| native_output((i, shape.clone())))
        .transpose()?;
    Ok((native_output((primary, shape))?, indices))
});

cpu_kernels!(@bind internal_kernel ArgsortLastDim (x, descending) {
    let (a, l) = parts(x);
    native_output((a.argsort_last_dim(l, descending)?, x.shape().clone()))
});
