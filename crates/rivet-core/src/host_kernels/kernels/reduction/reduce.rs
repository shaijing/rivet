//! Typed reductions over layouts with the selected axes permuted to the end.
use super::axis::arg_reduce_map;
use super::axis::mean_all_map;
use super::axis::mean_map;
use super::axis::reduce_all_map;
use super::axis::reduce_map;
use super::axis::var_map;
use super::log_sum_exp::LogSumExpOps;
use crate::HostStorage;
use crate::host_kernels::IntoHostStorageBuffer;
use crate::host_kernels::storage::aligned;
use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::tensor::ops::element::ReduceElement;
use crate::tensor::ops::{Aggregate, Reduction, Scan};
use crate::{Error, Layout, LayoutRef, Result, StridedIndex};

use crate::tensor::ops::element::Number;

use crate::host_kernels::adapter::StorageResult;
use crate::tensor::ops::infer::ReductionPlan;
use crate::{DType, OpId, ReduceOp};

fn single(value: HostStorage) -> (HostStorage, Option<HostStorage>) {
    (value, None)
}

fn reduce_axis(
    x: &HostStorage,
    layout: LayoutRef<'_>,
    plan: &ReductionPlan,
    op: ReduceOp,
) -> StorageResult {
    x.reduce_dim(layout, plan.axes[0], plan.keep, op)
        .map(single)
}

fn reduce_all(
    x: &HostStorage,
    layout: LayoutRef<'_>,
    _: &ReductionPlan,
    op: ReduceOp,
) -> StorageResult {
    x.reduce_all(layout, op).map(single)
}

fn reduce_dims(
    x: &HostStorage,
    layout: LayoutRef<'_>,
    plan: &ReductionPlan,
    op: ReduceOp,
    aggregate: Aggregate,
) -> StorageResult {
    if plan.axes.len() == 1 {
        reduce_axis(x, layout, plan, op)
    } else if plan.axes.len() == layout.dims().len() {
        reduce_all(x, layout, plan, op)
    } else {
        x.reduce_groups(layout, plan, aggregate, false)
    }
}

fn mean_all(x: &HostStorage, layout: LayoutRef<'_>, plan: &ReductionPlan) -> StorageResult {
    if x.dtype() == DType::I64 {
        return x.reduce_groups(layout, plan, Aggregate::Mean, false);
    }
    x.mean_all(layout).map(single)
}

fn mean_axis(x: &HostStorage, layout: LayoutRef<'_>, plan: &ReductionPlan) -> StorageResult {
    if x.dtype() == DType::I64 {
        return x.reduce_groups(layout, plan, Aggregate::Mean, false);
    }
    x.mean_dim(layout, plan.axes[0], plan.keep).map(single)
}

fn mean_dims(x: &HostStorage, layout: LayoutRef<'_>, plan: &ReductionPlan) -> StorageResult {
    if x.dtype().is_float() && plan.axes.len() == 1 {
        return mean_axis(x, layout, plan);
    }
    x.reduce_groups(layout, plan, Aggregate::Mean, false)
}

fn variance_axis(x: &HostStorage, layout: LayoutRef<'_>, plan: &ReductionPlan) -> StorageResult {
    if x.dtype() == DType::I64 {
        return x.reduce_groups(layout, plan, Aggregate::Variance, false);
    }
    x.var_dim(layout, plan.axes[0], plan.keep).map(single)
}

fn log_sum_exp(
    x: &HostStorage,
    layout: LayoutRef<'_>,
    plan: &ReductionPlan,
    id: OpId,
) -> StorageResult {
    let Some((&last, rest)) = plan.axes.split_last() else {
        return Err(Error::InvalidArgument {
            op: id.name(),
            reason: "missing axis",
        });
    };
    let mut values = x.log_sum_exp(layout, last)?;
    let mut shape = layout.shape().clone().reduced(&[last], false);
    for &axis in rest.iter().rev() {
        values = values.log_sum_exp(Layout::contiguous(&shape).as_ref(), axis)?;
        shape = shape.reduced(&[axis], false);
    }
    Ok(single(values))
}

host_kernels! { KERNELS;
    FLOATS => [
        LogSumExp: Reduction(log_sum_exp, OpId::LogSumExp),
        LogSumExpDims: Reduction(log_sum_exp, OpId::LogSumExpDims),
        LogSumExpKeepdim: Reduction(log_sum_exp, OpId::LogSumExpKeepdim),
    ],
    ALL => [
        Sum: Reduction(reduce_axis, ReduceOp::Sum),
        Mean: Reduction(mean_axis),
        Min: Reduction(reduce_axis, ReduceOp::Min),
        Max: Reduction(reduce_axis, ReduceOp::Max),
        Var: Reduction(variance_axis),
        Std: Reduction(HostStorage::reduce_groups, Aggregate::Std, false),
        VarMean: TypedPairReduction(HostStorage::reduce_groups, Aggregate::Variance, true),
        StdMean: TypedPairReduction(HostStorage::reduce_groups, Aggregate::Std, true),
        Prod: Reduction(HostStorage::reduce_groups, Aggregate::Product, false),
        Cumsum: Axis(|[(x, l)], axis| x.scan(l, axis, Scan::Sum)),
        Cumprod: Axis(|[(x, l)], axis| x.scan(l, axis, Scan::Product)),
        Cummin: TypedPairAxis(|[(x, l)], axis| x.scan(l, axis, Scan::Min)),
        Cummax: TypedPairAxis(|[(x, l)], axis| x.scan(l, axis, Scan::Max)),
        ArgMin: Reduction(reduce_axis, ReduceOp::ArgMin),
        ArgMax: Reduction(reduce_axis, ReduceOp::ArgMax),
        SumAll: Reduction(reduce_all, ReduceOp::Sum),
        SumDims: Reduction(reduce_dims, ReduceOp::Sum, Aggregate::Sum),
        MinDims: Reduction(reduce_dims, ReduceOp::Min, Aggregate::Min),
        MaxDims: Reduction(reduce_dims, ReduceOp::Max, Aggregate::Max),
        SumKeepdim: Reduction(reduce_axis, ReduceOp::Sum),
        MinAll: Reduction(reduce_all, ReduceOp::Min),
        MinKeepdim: Reduction(reduce_axis, ReduceOp::Min),
        MaxAll: Reduction(reduce_all, ReduceOp::Max),
        MaxKeepdim: Reduction(reduce_axis, ReduceOp::Max),
        MeanAll: Reduction(mean_all),
        MeanKeepdim: Reduction(mean_axis),
        MeanDims: Reduction(mean_dims),
        ArgMinKeepdim: Reduction(reduce_axis, ReduceOp::ArgMin),
        ArgMaxKeepdim: Reduction(reduce_axis, ReduceOp::ArgMax),
        ProdAll: Reduction(HostStorage::reduce_groups, Aggregate::Product, false),
        ProdDims: Reduction(HostStorage::reduce_groups, Aggregate::Product, false),
        ProdKeepdim: Reduction(HostStorage::reduce_groups, Aggregate::Product, false),
        StdDims: Reduction(HostStorage::reduce_groups, Aggregate::Std, false),
        StdKeepdim: Reduction(HostStorage::reduce_groups, Aggregate::Std, false),
        StdMeanDims: TypedPairReduction(HostStorage::reduce_groups, Aggregate::Std, true),
        StdWithCorrection: Reduction(HostStorage::reduce_groups, Aggregate::Std, false),
        VarDims: Reduction(HostStorage::reduce_groups, Aggregate::Variance, false),
        VarKeepdim: Reduction(variance_axis),
        VarMeanDims: TypedPairReduction(HostStorage::reduce_groups, Aggregate::Variance, true),
        VarWithCorrection: Reduction(HostStorage::reduce_groups, Aggregate::Variance, false),
    ],
}

// Dispatch once per operation, with no scalar type checks in the inner loop.
macro_rules! dispatch {
    ($input:expr, $kernel:ident, $($args:expr),*) => {
        match $input {
            HostStorage::U8(v) => $kernel(v.as_slice(), $($args),*),
            HostStorage::U32(v) => $kernel(v.as_slice(), $($args),*),
            HostStorage::I16(v) => $kernel(v.as_slice(), $($args),*),
            HostStorage::I32(v) => $kernel(v.as_slice(), $($args),*),
            HostStorage::I64(v) => $kernel(v.as_slice(), $($args),*),
            HostStorage::F16(v) => $kernel(v.as_slice(), $($args),*),
            HostStorage::BF16(v) => $kernel(v.as_slice(), $($args),*),
            HostStorage::F32(v) => $kernel(v.as_slice(), $($args),*),
            HostStorage::F64(v) => $kernel(v.as_slice(), $($args),*),
        }
    };
}

fn aggregate<T: Number + IntoHostStorageBuffer>(
    input: &[T],
    layout: LayoutRef<'_>,
    plan: &Reduction,
) -> Result<(HostStorage, Option<HostStorage>)> {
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
        T::into_host_storage_buffer(out.finish()?),
        means
            .map(|m| m.finish().map(T::into_host_storage_buffer))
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

fn emit<T: Number>(
    mut group: impl Iterator<Item = T>,
    plan: &Reduction,
    out: &mut AlignedBufferBuilder<T>,
    means: &mut Option<AlignedBufferBuilder<T>>,
) -> Result<()> {
    if matches!(plan.op, Aggregate::Sum) {
        return out
            .write_next(group.fold(T::zero(), ReduceElement::add))
            .map_err(Into::into);
    }
    if matches!(plan.op, Aggregate::Min | Aggregate::Max) {
        let min = matches!(plan.op, Aggregate::Min);
        let first = group.next().ok_or(Error::StorageOutOfBounds)?;
        return out
            .write_next(group.fold(first, |current, value| {
                if better(current, value, min) {
                    value
                } else {
                    current
                }
            }))
            .map_err(Into::into);
    }
    if matches!(plan.op, Aggregate::Product) {
        return out
            .write_next(group.fold(T::from_f64(1.0), Number::mul))
            .map_err(Into::into);
    }
    if matches!(plan.op, Aggregate::Mean) {
        // A signed 128-bit sum holds at most usize::MAX i64 inputs.
        let mean = if T::DTYPE.is_int() {
            T::from_integer(group.map(Number::integer).sum::<i128>() / plan.width as i128)
        } else {
            T::from_f64(group.map(ReduceElement::to_f64).sum::<f64>() / plan.width as f64)
        };
        return out.write_next(mean).map_err(Into::into);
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
    .map_err(Into::into)
}

fn scan_storage<T: Number + IntoHostStorageBuffer>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    op: Scan,
) -> Result<(HostStorage, Option<HostStorage>)> {
    let (values, indices) = scan_map(values, layout, dim, op)?;
    Ok((
        T::into_host_storage_buffer(values),
        indices.map(HostStorage::I64),
    ))
}

fn scan_map<T: Number>(
    values: &[T],
    layout: LayoutRef<'_>,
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

trait ReduceOps: Sized {
    fn aggregate(&self, layout: LayoutRef<'_>, plan: &Reduction) -> Result<(Self, Option<Self>)>;
    fn scan(&self, layout: LayoutRef<'_>, dim: usize, op: Scan) -> Result<(Self, Option<Self>)>;
    fn reduce_groups(
        &self,
        layout: LayoutRef<'_>,
        plan: &ReductionPlan,
        op: Aggregate,
        include_mean: bool,
    ) -> StorageResult;
    fn reduce_dim(
        &self,
        layout: LayoutRef<'_>,
        dim: usize,
        keepdim: bool,
        op: ReduceOp,
    ) -> Result<Self>;
    fn reduce_all(&self, layout: LayoutRef<'_>, op: ReduceOp) -> Result<Self>;
    fn mean_dim(&self, layout: LayoutRef<'_>, dim: usize, keepdim: bool) -> Result<Self>;
    fn mean_all(&self, layout: LayoutRef<'_>) -> Result<Self>;
    fn var_dim(&self, layout: LayoutRef<'_>, dim: usize, keepdim: bool) -> Result<Self>;
}

impl ReduceOps for HostStorage {
    fn aggregate(&self, layout: LayoutRef<'_>, plan: &Reduction) -> Result<(Self, Option<Self>)> {
        dispatch!(self, aggregate, layout, plan)
    }

    fn scan(&self, layout: LayoutRef<'_>, dim: usize, op: Scan) -> Result<(Self, Option<Self>)> {
        dispatch!(self, scan_storage, layout, dim, op)
    }

    /// Read groups through a permuted layout without copying.
    fn reduce_groups(
        &self,
        layout: LayoutRef<'_>,
        plan: &ReductionPlan,
        op: Aggregate,
        include_mean: bool,
    ) -> StorageResult {
        let axes = plan.axes.as_slice();
        let count = plan.shape.checked_elem_count()?;
        let reduced: Vec<_> = axes.iter().map(|&i| layout.dims()[i]).collect();
        let width = match crate::tensor::checked_element_count(&reduced) {
            Err(Error::ShapeElementCountOverflow) if count == 0 => usize::MAX,
            result => result?,
        };
        let order: Vec<_> = (0..layout.dims().len())
            .filter(|i| axes.binary_search(i).is_err())
            .chain(axes.iter().copied())
            .collect();
        let layout = layout.permute(&order)?;
        self.aggregate(
            layout.as_ref(),
            &Reduction {
                op,
                width,
                count,
                correction: plan.correction,
                include_mean,
            },
        )
    }

    fn reduce_dim(
        &self,
        layout: LayoutRef<'_>,
        dim: usize,
        keepdim: bool,
        op: ReduceOp,
    ) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    match op {
                        ReduceOp::ArgMin | ReduceOp::ArgMax => Ok(Self::I64(aligned(
                            arg_reduce_map(values, layout, dim, keepdim, op)?,
                        )?)),
                        ReduceOp::Sum | ReduceOp::Min | ReduceOp::Max => Ok(Self::$variant(
                            aligned(reduce_map(values, layout, dim, keepdim, op)?)?,
                        )),
                    }
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::U8(_) => dispatch!(U8, u8),
            Self::U32(_) => dispatch!(U32, u32),
            Self::I16(_) => dispatch!(I16, i16),
            Self::I32(_) => dispatch!(I32, i32),
            Self::I64(_) => dispatch!(I64, i64),
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
        }
    }

    fn reduce_all(&self, layout: LayoutRef<'_>, op: ReduceOp) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(reduce_all_map(
                        values, layout, op,
                    )?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::U8(_) => dispatch!(U8, u8),
            Self::U32(_) => dispatch!(U32, u32),
            Self::I16(_) => dispatch!(I16, i16),
            Self::I32(_) => dispatch!(I32, i32),
            Self::I64(_) => dispatch!(I64, i64),
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
        }
    }

    fn mean_dim(&self, layout: LayoutRef<'_>, dim: usize, keepdim: bool) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(mean_map(
                        values, layout, dim, keepdim,
                    )?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::U8(_) => dispatch!(U8, u8),
            Self::U32(_) => dispatch!(U32, u32),
            Self::I16(_) => dispatch!(I16, i16),
            Self::I32(_) => dispatch!(I32, i32),
            Self::I64(_) => dispatch!(I64, i64),
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
        }
    }

    fn mean_all(&self, layout: LayoutRef<'_>) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(mean_all_map(values, layout)?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::U8(_) => dispatch!(U8, u8),
            Self::U32(_) => dispatch!(U32, u32),
            Self::I16(_) => dispatch!(I16, i16),
            Self::I32(_) => dispatch!(I32, i32),
            Self::I64(_) => dispatch!(I64, i64),
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
        }
    }

    fn var_dim(&self, layout: LayoutRef<'_>, dim: usize, keepdim: bool) -> Result<Self> {
        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                if let Self::$variant(values) = self {
                    Ok(Self::$variant(aligned(var_map(
                        values, layout, dim, keepdim,
                    )?)?))
                } else {
                    unreachable!()
                }
            };
        }

        match self {
            Self::U8(_) => dispatch!(U8, u8),
            Self::U32(_) => dispatch!(U32, u32),
            Self::I16(_) => dispatch!(I16, i16),
            Self::I32(_) => dispatch!(I32, i32),
            Self::I64(_) => dispatch!(I64, i64),
            Self::BF16(_) => dispatch!(BF16, bf16),
            Self::F16(_) => dispatch!(F16, f16),
            Self::F32(_) => dispatch!(F32, f32),
            Self::F64(_) => dispatch!(F64, f64),
        }
    }
}
