//! Typed reductions over layouts with the selected axes permuted to the end.
use super::CpuStorage;
use super::buffer::{AlignedBuffer, AlignedBufferBuilder};
use super::utils::{ReduceElement, ValidatedValues};
use crate::backend::native::IntoCpuStorageBuffer;
use crate::tensor::ops::{Aggregate, Reduction, Scan};
use crate::{Error, Layout, Result, StridedIndex};

use crate::tensor::ops::element::Number;

use crate::Storage::Cpu;
use crate::backend::Operand;
use crate::backend::native::dispatch::StorageResult;
use crate::tensor::ops::infer::ReductionPlan;
use crate::{OpId, ReduceOp};

fn operand<'a>(id: OpId, inputs: &[Operand<'a>]) -> Result<(&'a CpuStorage, &'a Layout)> {
    let &[(Cpu(x), layout)] = inputs else {
        return Err(Error::UnsupportedBackendOperation { op: id.name() });
    };
    Ok((x, layout))
}

fn reduce(id: OpId, inputs: &[Operand<'_>], plan: &ReductionPlan, op: Aggregate) -> StorageResult {
    let (x, layout) = operand(id, inputs)?;
    x.execute_reduction(layout, id, plan, op)
        .map(|(a, b)| (Cpu(a), b.map(Cpu)))
}

fn arg_reduce(
    id: OpId,
    inputs: &[Operand<'_>],
    plan: &ReductionPlan,
    op: ReduceOp,
) -> StorageResult {
    let (x, layout) = operand(id, inputs)?;
    Ok((
        Cpu(x.reduce_dim(layout, plan.axes[0], plan.keep, op)?),
        None,
    ))
}

fn log_sum_exp(id: OpId, inputs: &[Operand<'_>], plan: &ReductionPlan) -> StorageResult {
    let (x, layout) = operand(id, inputs)?;
    let Some((&last, rest)) = plan.axes.split_last() else {
        return Err(Error::InvalidArgument {
            op: id.name(),
            reason: "missing axis",
        });
    };
    let mut values = x.log_sum_exp(layout, last)?;
    let mut shape = layout.shape().clone().reduced(&[last], false);
    for &axis in rest.iter().rev() {
        values = values.log_sum_exp(&Layout::contiguous(&shape), axis)?;
        shape = shape.reduced(&[axis], false);
    }
    Ok((Cpu(values), None))
}

fn scan(id: OpId, inputs: &[Operand<'_>], axis: usize, op: Scan) -> StorageResult {
    let (x, layout) = operand(id, inputs)?;
    x.scan(layout, axis, op).map(|(a, b)| (Cpu(a), b.map(Cpu)))
}

fn cumsum(id: OpId, inputs: &[Operand<'_>], axis: usize) -> StorageResult {
    let (x, layout) = operand(id, inputs)?;
    Ok((Cpu(x.cumsum(layout, axis)?), None))
}

cpu_kernels! { KERNELS;
    FLOATS => [
        LogSumExp: Reduction(log_sum_exp),
        LogSumExpDims: Reduction(log_sum_exp),
        LogSumExpKeepdim: Reduction(log_sum_exp),
    ],
    ALL => [
        Sum: Reduction(reduce, Aggregate::Sum),
        Mean: Reduction(reduce, Aggregate::Mean),
        Min: Reduction(reduce, Aggregate::Min),
        Max: Reduction(reduce, Aggregate::Max),
        Var: Reduction(reduce, Aggregate::Variance),
        Std: Reduction(reduce, Aggregate::Std),
        VarMean: Reduction(reduce, Aggregate::Variance),
        StdMean: Reduction(reduce, Aggregate::Std),
        Prod: Reduction(reduce, Aggregate::Product),
        Cumsum: Axis(cumsum),
        Cumprod: Axis(scan, Scan::Product),
        Cummin: Axis(scan, Scan::Min),
        Cummax: Axis(scan, Scan::Max),
        ArgMin: Reduction(arg_reduce, ReduceOp::ArgMin),
        ArgMax: Reduction(arg_reduce, ReduceOp::ArgMax),
        SumAll: Reduction(reduce, Aggregate::Sum),
        SumDims: Reduction(reduce, Aggregate::Sum),
        MinDims: Reduction(reduce, Aggregate::Min),
        MaxDims: Reduction(reduce, Aggregate::Max),
        SumKeepdim: Reduction(reduce, Aggregate::Sum),
        MinAll: Reduction(reduce, Aggregate::Min),
        MinKeepdim: Reduction(reduce, Aggregate::Min),
        MaxAll: Reduction(reduce, Aggregate::Max),
        MaxKeepdim: Reduction(reduce, Aggregate::Max),
        MeanAll: Reduction(reduce, Aggregate::Mean),
        MeanKeepdim: Reduction(reduce, Aggregate::Mean),
        MeanDims: Reduction(reduce, Aggregate::Mean),
        ArgMinKeepdim: Reduction(arg_reduce, ReduceOp::ArgMin),
        ArgMaxKeepdim: Reduction(arg_reduce, ReduceOp::ArgMax),
        ProdAll: Reduction(reduce, Aggregate::Product),
        ProdDims: Reduction(reduce, Aggregate::Product),
        ProdKeepdim: Reduction(reduce, Aggregate::Product),
        StdDims: Reduction(reduce, Aggregate::Std),
        StdKeepdim: Reduction(reduce, Aggregate::Std),
        StdMeanDims: Reduction(reduce, Aggregate::Std),
        StdWithCorrection: Reduction(reduce, Aggregate::Std),
        VarDims: Reduction(reduce, Aggregate::Variance),
        VarKeepdim: Reduction(reduce, Aggregate::Variance),
        VarMeanDims: Reduction(reduce, Aggregate::Variance),
        VarWithCorrection: Reduction(reduce, Aggregate::Variance),
    ],
}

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

fn aggregate<T: Number + IntoCpuStorageBuffer>(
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

fn scan_storage<T: Number + IntoCpuStorageBuffer>(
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

impl CpuStorage {
    /// Keep the specialized single-axis and global kernels. Other reductions
    /// read groups in logical order through a permuted layout without copying.
    fn execute_reduction(
        &self,
        layout: &Layout,
        id: crate::OpId,
        plan: &ReductionPlan,
        op: Aggregate,
    ) -> Result<(Self, Option<Self>)> {
        use crate::{DType, OpId::*, ReduceOp};
        let axes = plan.axes.as_slice();
        let keep = plan.keep;
        let single = |result: Result<Self>| result.map(|v| (v, None));
        let simple = match op {
            Aggregate::Sum => Some(ReduceOp::Sum),
            Aggregate::Min => Some(ReduceOp::Min),
            Aggregate::Max => Some(ReduceOp::Max),
            _ => None,
        };
        if let Some(kind) = simple {
            if let [axis] = axes
                && !matches!(id, SumAll | MinAll | MaxAll)
            {
                return single(self.reduce_dim(layout, *axis, keep, kind));
            }
            if axes.len() == layout.dims().len() {
                return single(self.reduce_all(layout, kind));
            }
        }
        if self.dtype() != DType::I64 {
            match (id, axes) {
                (MeanAll, _) => return single(self.mean_all(layout)),
                (Mean | MeanKeepdim, [i]) => return single(self.mean_dim(layout, *i, keep)),
                (MeanDims, [i]) if self.dtype().is_float() => {
                    return single(self.mean_dim(layout, *i, keep));
                }
                (Var | VarKeepdim, [i]) => return single(self.var_dim(layout, *i, keep)),
                _ => (),
            }
        }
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
            &layout,
            &Reduction {
                op,
                width,
                count,
                correction: plan.correction,
                include_mean: matches!(id, VarMean | StdMean | VarMeanDims | StdMeanDims),
            },
        )
    }
}
