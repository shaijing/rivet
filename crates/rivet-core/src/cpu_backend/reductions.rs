//! Typed reductions over layouts with the selected axes permuted to the end.
use super::CpuStorage;
use super::buffer::{AlignedBuffer, AlignedBufferBuilder};
use super::utils::{ReduceElement, ValidatedValues};
use crate::dtype::IntoCpuStorageBuffer;
use crate::{Error, Layout, Result, StridedIndex};

#[derive(Clone, Copy)]
pub(crate) enum Aggregate {
    Sum,
    Min,
    Max,
    Product,
    Mean,
    Variance,
    Std,
}

#[derive(Clone, Copy)]
pub(crate) enum Scan {
    Sum,
    Product,
    Min,
    Max,
}

pub(crate) trait Number: ReduceElement + IntoCpuStorageBuffer {
    fn mul(self, other: Self) -> Self;
    fn integer(self) -> i128 {
        unreachable!("integer conversion on a floating-point kernel")
    }
    fn from_integer(_: i128) -> Self {
        unreachable!("integer conversion on a floating-point kernel")
    }
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Number for $t {
            fn mul(self, other: Self) -> Self { self.wrapping_mul(other) }
            fn integer(self) -> i128 { self as i128 }
            fn from_integer(v: i128) -> Self { v as Self }
        }
    )*};
}
integers!(u8, u32, i16, i32, i64);

macro_rules! floats {
    ($($t:ty),*) => {$(
        impl Number for $t {
            fn mul(self, other: Self) -> Self { self * other }
        }
    )*};
}
floats!(half::f16, half::bf16, f32, f64);

// Dispatch once per operation, with no scalar type checks in the inner loop.
macro_rules! dispatch {
    ($input:expr, $kernel:ident, $($args:expr),*) => {
        match $input {
            CpuStorage::U8(v) => $kernel(v.as_slice(), $($args),*),
            CpuStorage::U32(v) => $kernel(v.as_slice(), $($args),*),
            CpuStorage::I16(v) => $kernel(v.as_slice(), $($args),*),
            CpuStorage::I32(v) => $kernel(v.as_slice(), $($args),*),
            CpuStorage::I64(v) => $kernel(v.as_slice(), $($args),*),
            CpuStorage::F16(v) => $kernel(v.as_slice(), $($args),*),
            CpuStorage::BF16(v) => $kernel(v.as_slice(), $($args),*),
            CpuStorage::F32(v) => $kernel(v.as_slice(), $($args),*),
            CpuStorage::F64(v) => $kernel(v.as_slice(), $($args),*),
        }
    };
}

pub(crate) struct Reduction {
    pub op: Aggregate,
    pub width: usize,
    pub count: usize,
    pub correction: usize,
    pub include_mean: bool,
}

impl CpuStorage {
    pub(crate) fn aggregate(
        &self,
        layout: &Layout,
        plan: &Reduction,
    ) -> Result<(Self, Option<Self>)> {
        dispatch!(self, aggregate, layout, plan)
    }

    pub(crate) fn scan(
        &self,
        layout: &Layout,
        dim: usize,
        op: Scan,
    ) -> Result<(Self, Option<Self>)> {
        dispatch!(self, scan_storage, layout, dim, op)
    }
}

fn aggregate<T: Number>(
    input: &[T],
    layout: &Layout,
    plan: &Reduction,
) -> Result<(CpuStorage, Option<CpuStorage>)> {
    let input = ValidatedValues::new(input, layout)?;
    let mut out = AlignedBufferBuilder::new(plan.count)?;
    let mut means = plan
        .include_mean
        .then(|| AlignedBufferBuilder::new(plan.count))
        .transpose()?;
    if plan.width == 0 {
        // Empty products and sums have multiplicative and additive identities.
        let identity = if matches!(plan.op, Aggregate::Product) {
            T::from_f64(1.0)
        } else {
            T::zero()
        };
        out.extend_repeated(identity, plan.count)?;
    } else if let Some((start, end)) = layout.contiguous_offsets() {
        for group in input.as_slice()[start..end].chunks_exact(plan.width) {
            emit(group.iter().copied(), plan, &mut out, &mut means)?;
        }
    } else {
        // Share one coordinate counter across all groups, including irregular
        // views, without allocating per group or packing the source.
        let mut indices = layout.strided_index();
        for _ in 0..plan.count {
            emit(
                indices.by_ref().take(plan.width).map(|i| input.read(i)),
                plan,
                &mut out,
                &mut means,
            )?;
        }
    }
    Ok((
        T::into_cpu_storage_buffer(out.finish()?),
        means
            .map(|m| m.finish().map(T::into_cpu_storage_buffer))
            .transpose()?,
    ))
}

// Stable ties retain the first index. Once a NaN is selected it is sticky.
fn better<T: ReduceElement>(current: T, candidate: T, min: bool) -> bool {
    !current.is_nan()
        && (candidate.is_nan()
            || if min {
                candidate.less(current)
            } else {
                candidate.greater(current)
            })
}

// Keep a scale of one for ordinary F64 groups. When the first nonzero
// value is extreme, a power of two protects squares without rounding the
// shift from the first observation. A later larger value can rescale both
// accumulators before its contribution is included.
fn moment_scale(value: f64) -> f64 {
    if !value.is_finite() || (1e-120..=1e120).contains(&value.abs()) {
        1.
    } else {
        f64::from_bits(value.to_bits() & 0x7ff0_0000_0000_0000).max(f64::MIN_POSITIVE)
    }
}

pub(super) fn scaled_moments(
    mut group: impl Iterator<Item = f64>,
    width: usize,
    correction: usize,
    std: bool,
) -> (f64, f64) {
    let origin = group.next().expect("validated nonempty moment group");
    let mut scale = moment_scale(origin);
    let mut sum = origin;
    let mut average = 0.;
    let mut m2 = if origin.is_finite() { 0. } else { f64::NAN };
    for (i, x) in group.enumerate() {
        sum += x;
        if x.abs() > scale * 1e120 && x.is_finite() {
            let next = moment_scale(x);
            let ratio = scale / next;
            average *= ratio;
            m2 = m2 * ratio * ratio;
            scale = next;
        }
        let centered = x / scale - origin / scale;
        let delta = centered - average;
        average += delta / (i + 2) as f64;
        m2 += delta * (centered - average);
    }
    let mean = if average.is_finite() {
        (origin / scale + average) * scale
    } else {
        sum / width as f64
    };
    let variance = m2 / (width - correction) as f64;
    let value = if std {
        variance.sqrt() * scale
    } else {
        variance * scale * scale
    };
    (value, mean)
}

fn emit<T: Number>(
    mut group: impl Iterator<Item = T>,
    plan: &Reduction,
    out: &mut AlignedBufferBuilder<T>,
    means: &mut Option<AlignedBufferBuilder<T>>,
) -> Result<()> {
    if matches!(plan.op, Aggregate::Sum) {
        return out.write_next(group.fold(T::zero(), ReduceElement::add));
    }
    if matches!(plan.op, Aggregate::Min | Aggregate::Max) {
        let min = matches!(plan.op, Aggregate::Min);
        let first = group.next().ok_or(Error::StorageOutOfBounds)?;
        return out.write_next(group.fold(first, |current, value| {
            if better(current, value, min) {
                value
            } else {
                current
            }
        }));
    }
    if matches!(plan.op, Aggregate::Product) {
        return out.write_next(group.fold(T::from_f64(1.0), Number::mul));
    }
    if matches!(plan.op, Aggregate::Mean) {
        // A signed 128-bit sum holds at most usize::MAX i64 inputs.
        let mean = if T::DTYPE.is_int() {
            T::from_integer(group.map(Number::integer).sum::<i128>() / plan.width as i128)
        } else {
            T::from_f64(group.map(ReduceElement::to_f64).sum::<f64>() / plan.width as f64)
        };
        return out.write_next(mean);
    }

    if T::DTYPE == crate::DType::F64 {
        let (value, mean) = scaled_moments(
            group.map(ReduceElement::to_f64),
            plan.width,
            plan.correction,
            matches!(plan.op, Aggregate::Std),
        );
        if let Some(means) = means {
            means.write_next(T::from_f64(mean))?;
        }
        return out.write_next(T::from_f64(value));
    }

    // Welford on differences from the first observation avoids rounding
    // small increments away when values share a large common offset.
    let first = group.next().ok_or(Error::StorageOutOfBounds)?;
    let mut integer_sum = if T::DTYPE.is_int() {
        first.integer()
    } else {
        0
    };
    let origin = first.to_f64();
    let mut sum = origin;
    let mut average = 0.0;
    let mut m2 = if origin.is_finite() { 0.0 } else { f64::NAN };
    for (i, x) in group.enumerate() {
        let centered = if T::DTYPE.is_int() {
            integer_sum += x.integer();
            (x.integer() - first.integer()) as f64
        } else {
            sum += x.to_f64();
            x.to_f64() - origin
        };
        let delta = centered - average;
        average += delta / (i + 2) as f64;
        m2 += delta * (centered - average);
    }
    if let Some(means) = means {
        let mean = if T::DTYPE.is_int() {
            T::from_integer(integer_sum / plan.width as i128)
        } else if average.is_finite() {
            T::from_f64(origin + average)
        } else {
            T::from_f64(sum / plan.width as f64)
        };
        means.write_next(mean)?;
    }
    let variance = m2 / (plan.width - plan.correction) as f64;
    out.write_next(T::from_f64(if matches!(plan.op, Aggregate::Std) {
        variance.sqrt()
    } else {
        variance
    }))
}

fn scan_storage<T: Number>(
    values: &[T],
    layout: &Layout,
    dim: usize,
    op: Scan,
) -> Result<(CpuStorage, Option<CpuStorage>)> {
    let (values, indices) = scan_map(values, layout, dim, op)?;
    Ok((
        T::into_cpu_storage_buffer(values),
        indices.map(CpuStorage::I64),
    ))
}

pub(crate) fn scan_map<T: Number>(
    values: &[T],
    layout: &Layout,
    dim: usize,
    op: Scan,
) -> Result<(AlignedBuffer<T>, Option<AlignedBuffer<i64>>)> {
    let axis_len = *layout.dims().get(dim).ok_or(Error::InvalidDim {
        dim,
        rank: layout.dims().len(),
    })?;
    let values = ValidatedValues::new(values, layout)?;
    let output_len = layout.checked_elem_count()?;
    let mut builder = AlignedBufferBuilder::new(output_len)?;
    let mut indices = matches!(op, Scan::Min | Scan::Max)
        .then(|| AlignedBufferBuilder::new(output_len))
        .transpose()?;
    if output_len != 0 {
        let axis_stride = layout.stride()[dim];
        let inner = layout.dims()[dim + 1..].iter().product::<usize>();
        let block_len = axis_len * inner;
        let mut lane_dims = layout.dims().to_vec();
        lane_dims.remove(dim);
        let mut lane_strides = layout.stride().to_vec();
        lane_strides.remove(dim);
        let lanes = StridedIndex::new(&lane_dims, &lane_strides, layout.start_offset());

        let fill = |output: *mut T, positions: Option<*mut i64>| {
            for (lane, source_base) in lanes.enumerate() {
                let output_base = (lane / inner) * block_len + lane % inner;
                let mut running = match op {
                    Scan::Sum => T::zero(),
                    Scan::Product => T::from_f64(1.0),
                    Scan::Min | Scan::Max => values.read(source_base),
                };
                let mut best = 0i64;
                for offset in 0..axis_len {
                    let value = values.read(source_base + offset * axis_stride);
                    match op {
                        Scan::Sum => running = running.add(value),
                        Scan::Product => running = running.mul(value),
                        Scan::Min | Scan::Max => {
                            if better(running, value, matches!(op, Scan::Min)) {
                                running = value;
                                best = offset as i64;
                            }
                        }
                    }
                    let dest = output_base + offset * inner;
                    // SAFETY: each lane owns one column of each checked axis_len by
                    // inner block. Both builders have output_len slots. Every
                    // destination is initialized exactly once.
                    unsafe {
                        output.add(dest).write(running);
                        if let Some(positions) = positions {
                            positions.add(dest).write(best);
                        }
                    }
                }
            }
            true
        };
        // SAFETY: fill initializes the entire allocation of each supplied
        // builder, including both outputs for extrema.
        unsafe {
            builder.try_initialize(|out| match &mut indices {
                Some(indexes) => indexes.try_initialize(|p| fill(out, Some(p))),
                None => fill(out, None),
            });
        }
    }
    Ok((
        builder.finish()?,
        indices.map(AlignedBufferBuilder::finish).transpose()?,
    ))
}
