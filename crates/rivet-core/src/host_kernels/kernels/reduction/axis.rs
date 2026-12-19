//! Axis and global reduction loops.
use crate::host_kernels::storage::aligned_one;
use crate::host_kernels::storage::checked_slice;
use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::tensor::ops::element::ReduceElement;
use crate::tensor::ops::element::select_extreme;
use crate::{Error, LayoutRef, Result, StridedIndex};
use crate::{ReduceOp, Shape};

pub(super) fn output_coordinates(dims: &[usize], mut index: usize) -> Vec<usize> {
    let mut coordinates = vec![0; dims.len()];
    for axis in (0..dims.len()).rev() {
        coordinates[axis] = index % dims[axis];
        index /= dims[axis];
    }
    coordinates
}

pub(super) fn output_dims_for_dim(dims: &[usize], dim: usize, keepdim: bool) -> Vec<usize> {
    Shape::from(dims).reduced(&[dim], keepdim).into_dims()
}

pub(super) fn input_base_index(
    layout: LayoutRef<'_>,
    dim: usize,
    output_coordinates: &[usize],
    keepdim: bool,
) -> Result<usize> {
    let mut output_axis = 0;
    let mut index = layout.start_offset();
    for axis in 0..layout.dims().len() {
        if axis == dim {
            continue;
        }
        let coordinate = if keepdim {
            output_coordinates[axis]
        } else {
            let coordinate = output_coordinates[output_axis];
            output_axis += 1;
            coordinate
        };
        index = index
            .checked_add(
                coordinate
                    .checked_mul(layout.stride()[axis])
                    .ok_or(Error::StorageOutOfBounds)?,
            )
            .ok_or(Error::StorageOutOfBounds)?;
    }
    Ok(index)
}

fn reduce_contiguous_axis<T: Copy, U>(
    values: &ValidatedValues<'_, T>,
    layout: LayoutRef<'_>,
    dim: usize,
    output_len: usize,
    mut reduce: impl FnMut(&[T]) -> U,
) -> Result<Option<AlignedBuffer<U>>> {
    let len = layout.dims()[dim];
    if dim + 1 != layout.dims().len() || len == 0 || (len > 1 && layout.stride()[dim] != 1) {
        return Ok(None);
    }

    let mut output = AlignedBufferBuilder::new(output_len)?;
    if output_len == 0 {
        return output.finish().map(Some).map_err(Into::into);
    }
    if let Some((start, end)) = layout.contiguous_offsets() {
        for row in checked_slice(values.as_slice(), start, end)?.chunks_exact(len) {
            output.write_next(reduce(row))?;
        }
    } else {
        let rows = StridedIndex::new(
            &layout.dims()[..dim],
            &layout.stride()[..dim],
            layout.start_offset(),
        );
        for start in rows {
            output.write_next(reduce(values.block(start, len)?))?;
        }
    }
    output.finish().map(Some).map_err(Into::into)
}

#[inline]
fn better_index_candidate<T: ReduceElement>(best: T, candidate: T, use_min: bool) -> bool {
    if best.is_nan() {
        false
    } else if candidate.is_nan() {
        true
    } else if use_min {
        candidate.less(best)
    } else {
        candidate.greater(best)
    }
}

pub(super) fn reduce_map<T: ReduceElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    keepdim: bool,
    op: ReduceOp,
) -> Result<AlignedBuffer<T>> {
    if dim >= layout.dims().len() {
        return Err(Error::InvalidDim {
            dim,
            rank: layout.dims().len(),
        });
    }
    let output_dims = output_dims_for_dim(layout.dims(), dim, keepdim);
    let output_len = Shape::from(output_dims.clone()).checked_elem_count()?;
    let reduce_len = layout.dims()[dim];
    if reduce_len == 0 && matches!(op, ReduceOp::Min | ReduceOp::Max) {
        return Err(Error::EmptyReduction {
            op: if op == ReduceOp::Min { "min" } else { "max" },
            dim,
        });
    }
    let values = ValidatedValues::new(values, layout)?;
    if let Some(output) = match op {
        ReduceOp::Sum => reduce_contiguous_axis(&values, layout, dim, output_len, |row| {
            row.iter().copied().fold(T::zero(), T::add)
        })?,
        ReduceOp::Min | ReduceOp::Max => {
            let use_min = op == ReduceOp::Min;
            reduce_contiguous_axis(&values, layout, dim, output_len, |row| {
                T::contiguous_extreme(row[0], &row[1..], use_min)
            })?
        }
        ReduceOp::ArgMin | ReduceOp::ArgMax => unreachable!("arg reductions use arg_reduce_map"),
    } {
        return Ok(output);
    }
    let mut builder = AlignedBufferBuilder::new(output_len)?;
    for output_index in 0..output_len {
        let coordinates = output_coordinates(&output_dims, output_index);
        let base = input_base_index(layout, dim, &coordinates, keepdim)?;
        match op {
            ReduceOp::Sum => {
                let mut value = T::zero();
                for offset in 0..reduce_len {
                    let index = base
                        .checked_add(
                            offset
                                .checked_mul(layout.stride()[dim])
                                .ok_or(Error::StorageOutOfBounds)?,
                        )
                        .ok_or(Error::StorageOutOfBounds)?;
                    value = value.add(values.read(index));
                }
                builder.write_next(value)?;
            }
            ReduceOp::Min | ReduceOp::Max => {
                let use_min = op == ReduceOp::Min;
                let first = values.read(base);
                let mut value = first;
                for offset in 1..reduce_len {
                    let index = base
                        .checked_add(
                            offset
                                .checked_mul(layout.stride()[dim])
                                .ok_or(Error::StorageOutOfBounds)?,
                        )
                        .ok_or(Error::StorageOutOfBounds)?;
                    value = select_extreme(value, values.read(index), use_min);
                }
                builder.write_next(value)?;
            }
            ReduceOp::ArgMin | ReduceOp::ArgMax => {
                unreachable!("arg reductions use arg_reduce_map")
            }
        }
    }
    builder.finish().map_err(Into::into)
}

pub(super) fn arg_reduce_map<T: ReduceElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    keepdim: bool,
    op: ReduceOp,
) -> Result<AlignedBuffer<i64>> {
    if dim >= layout.dims().len() {
        return Err(Error::InvalidDim {
            dim,
            rank: layout.dims().len(),
        });
    }
    let output_dims = output_dims_for_dim(layout.dims(), dim, keepdim);
    let output_len = Shape::from(output_dims.clone()).checked_elem_count()?;
    let reduce_len = layout.dims()[dim];
    if reduce_len == 0 {
        return Err(Error::EmptyReduction {
            op: if op == ReduceOp::ArgMin {
                "argmin"
            } else {
                "argmax"
            },
            dim,
        });
    }
    let values = ValidatedValues::new(values, layout)?;
    let use_min = op == ReduceOp::ArgMin;
    if let Some(output) = reduce_contiguous_axis(&values, layout, dim, output_len, |row| {
        let mut best_index = 0;
        let mut best = row[0];
        for (offset, &candidate) in row[1..].iter().enumerate() {
            if better_index_candidate(best, candidate, use_min) {
                best = candidate;
                best_index = offset + 1;
            }
        }
        best_index as i64
    })? {
        return Ok(output);
    }
    let mut builder = AlignedBufferBuilder::new(output_len)?;
    for output_index in 0..output_len {
        let coordinates = output_coordinates(&output_dims, output_index);
        let base = input_base_index(layout, dim, &coordinates, keepdim)?;
        let mut best_index = 0usize;
        let mut best = values.read(base);
        for offset in 1..reduce_len {
            let index = base
                .checked_add(
                    offset
                        .checked_mul(layout.stride()[dim])
                        .ok_or(Error::StorageOutOfBounds)?,
                )
                .ok_or(Error::StorageOutOfBounds)?;
            let candidate = values.read(index);
            if better_index_candidate(best, candidate, use_min) {
                best = candidate;
                best_index = offset;
            }
        }
        builder.write_next(best_index as i64)?;
    }
    builder.finish().map_err(Into::into)
}

pub(super) fn reduce_all_map<T: ReduceElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    op: ReduceOp,
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    match op {
        ReduceOp::Sum => {
            let mut value = T::zero();
            for index in layout.strided_index() {
                value = value.add(values.read(index));
            }
            aligned_one(value)
        }
        ReduceOp::Min | ReduceOp::Max => {
            let mut indices = layout.strided_index();
            let first_index = indices.next().ok_or(Error::EmptyReduction {
                op: if op == ReduceOp::Min {
                    "min_all"
                } else {
                    "max_all"
                },
                dim: 0,
            })?;
            let mut value = values.read(first_index);
            let use_min = op == ReduceOp::Min;
            for index in indices {
                value = select_extreme(value, values.read(index), use_min);
            }
            aligned_one(value)
        }
        ReduceOp::ArgMin | ReduceOp::ArgMax => {
            unreachable!("arg reductions are dimension-only")
        }
    }
}

pub(super) fn mean_map<T: ReduceElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    keepdim: bool,
) -> Result<AlignedBuffer<T>> {
    reduce_f64_map(values, layout, dim, keepdim, false)
}

pub(super) fn var_map<T: ReduceElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    keepdim: bool,
) -> Result<AlignedBuffer<T>> {
    reduce_f64_map(values, layout, dim, keepdim, true)
}

fn reduce_f64_map<T: ReduceElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    keepdim: bool,
    variance: bool,
) -> Result<AlignedBuffer<T>> {
    if dim >= layout.dims().len() {
        return Err(Error::InvalidDim {
            dim,
            rank: layout.dims().len(),
        });
    }
    let output_dims = output_dims_for_dim(layout.dims(), dim, keepdim);
    let output_len = Shape::from(output_dims.clone()).checked_elem_count()?;
    let reduce_len = layout.dims()[dim];
    if reduce_len == 0 {
        return Err(Error::EmptyReduction {
            op: if variance { "var" } else { "mean" },
            dim,
        });
    }
    if variance && reduce_len < 2 {
        return Err(Error::InvalidReduction {
            op: "var",
            dim,
            minimum: 2,
            actual: reduce_len,
        });
    }
    let values = ValidatedValues::new(values, layout)?;
    if let Some(output) = reduce_contiguous_axis(&values, layout, dim, output_len, |row| {
        let sum = row.iter().fold(0.0, |sum, &value| sum + value.to_f64());
        let mean = sum / reduce_len as f64;
        let value = if variance {
            let squared_error = row.iter().fold(0.0, |sum, &value| {
                let delta = value.to_f64() - mean;
                sum + delta * delta
            });
            squared_error / (reduce_len - 1) as f64
        } else {
            mean
        };
        T::from_f64(value)
    })? {
        return Ok(output);
    }
    let mut builder = AlignedBufferBuilder::new(output_len)?;
    for output_index in 0..output_len {
        let coordinates = output_coordinates(&output_dims, output_index);
        let base = input_base_index(layout, dim, &coordinates, keepdim)?;
        let mut sum = 0.0;
        for offset in 0..reduce_len {
            let index = base
                .checked_add(
                    offset
                        .checked_mul(layout.stride()[dim])
                        .ok_or(Error::StorageOutOfBounds)?,
                )
                .ok_or(Error::StorageOutOfBounds)?;
            sum += values.read(index).to_f64();
        }
        let mean = sum / reduce_len as f64;
        let value = if variance {
            let mut squared_error = 0.0;
            for offset in 0..reduce_len {
                let index = base
                    .checked_add(
                        offset
                            .checked_mul(layout.stride()[dim])
                            .ok_or(Error::StorageOutOfBounds)?,
                    )
                    .ok_or(Error::StorageOutOfBounds)?;
                let delta = values.read(index).to_f64() - mean;
                squared_error += delta * delta;
            }
            squared_error / (reduce_len - 1) as f64
        } else {
            mean
        };
        builder.write_next(T::from_f64(value))?;
    }
    builder.finish().map_err(Into::into)
}

pub(super) fn mean_all_map<T: ReduceElement>(
    values: &[T],
    layout: LayoutRef<'_>,
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    let mut count = 0usize;
    let mut sum = 0.0;
    for index in layout.strided_index() {
        sum += values.read(index).to_f64();
        count += 1;
    }
    if count == 0 {
        return Err(Error::EmptyReduction {
            op: "mean_all",
            dim: 0,
        });
    }
    aligned_one(T::from_f64(sum / count as f64))
}
