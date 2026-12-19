use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Error, Layout, Result, Shape};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Slice;
    285: Slice => Tensor::slice, Composite, Fixed(1) -> Tensor [indices] => view eager(shared all) host(all) jvp(Linear) batch(Slice) ir(Slice "rivet.slice") lowering(StableHlo);
}

/// One component of a basic multidimensional [`Tensor::slice`] selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorIndex {
    /// Select one element and remove its axis. Negative indices count from the end.
    Index(isize),
    /// Half-open range with Python-style clipping and defaults for omitted bounds.
    Slice {
        start: Option<isize>,
        stop: Option<isize>,
        step: isize,
    },
    /// Expand to full slices over the remaining axes. Allowed at most once.
    Ellipsis,
    /// Insert a length-one axis without consuming an input axis.
    NewAxis,
}

impl Tensor {
    /// Apply basic indexing. Unspecified trailing axes are retained.
    ///
    /// Positive steps, integer indexing and inserted axes share storage. With
    /// any negative step, the selected elements are copied once into a fresh
    /// contiguous tensor because layouts use unsigned strides.
    ///
    /// ```
    /// use rivet_core::{Device, Tensor, TensorIndex::{Index, Slice}};
    /// let t = Tensor::arange(0i32, 8, &Device::Cpu)?.reshape((2, 4))?;
    /// let row = t.slice(&[Index(-1), Slice { start: Some(1), stop: None, step: 2 }])?;
    /// assert_eq!(row.to_vec::<i32>()?, [5, 7]);
    /// assert!(row.same_storage(&t));
    /// # Ok::<_, rivet_core::Error>(())
    /// ```
    pub fn slice(&self, indices: &[TensorIndex]) -> Result<Self> {
        bind(primitives::Slice, [self], indices)
    }
}

impl crate::LayoutRef<'_> {
    // Select the smallest forward view first. Each reversed axis is recorded
    // in output coordinates so inserted and removed axes need no later remap.
    pub(crate) fn slice_plan(&self, indices: &[TensorIndex]) -> Result<(Layout, Vec<usize>)> {
        use crate::TensorIndex::*;
        let mut consumed = 0;
        let mut inserted = 0;
        let mut ellipsis = false;
        for index in indices {
            match index {
                Index(_) | Slice { .. } => consumed += 1,
                NewAxis => inserted += 1,
                Ellipsis if ellipsis => {
                    return Err(Error::InvalidSlice {
                        reason: "only one ellipsis is allowed",
                    });
                }
                Ellipsis => ellipsis = true,
            }
        }
        let rank = self.dims().len();
        let omitted = rank.checked_sub(consumed).ok_or(Error::InvalidSlice {
            reason: "too many indices for tensor",
        })?;
        let mut dims = Vec::with_capacity(rank + inserted);
        let mut strides = Vec::with_capacity(rank + inserted);
        let mut reverse = Vec::new();
        let mut axis = 0;
        let mut offset = self.start_offset();
        for &index in indices {
            let first = match index {
                NewAxis => {
                    dims.push(1);
                    strides.push(0);
                    continue;
                }
                Ellipsis => {
                    dims.extend_from_slice(&self.dims()[axis..axis + omitted]);
                    strides.extend_from_slice(&self.stride()[axis..axis + omitted]);
                    axis += omitted;
                    continue;
                }
                Index(i) => normalize_index(i, self.dims()[axis])?,
                Slice { start, stop, step } => {
                    let (first, count) = normalize_slice(self.dims()[axis], start, stop, step)?;
                    if step < 0 {
                        reverse.push(dims.len());
                    }
                    dims.push(count);
                    let stride = self.stride()[axis];
                    // An empty or singleton slice never uses a second address.
                    // A step larger than the axis can also overflow the byte
                    // stride on export, so retain the original stride there.
                    let step = step.unsigned_abs();
                    strides.push(if count == 0 || step > self.dims()[axis] {
                        stride
                    } else {
                        stride.checked_mul(step).ok_or(Error::StorageOutOfBounds)?
                    });
                    first
                }
            };
            offset = first
                .checked_mul(self.stride()[axis])
                .and_then(|delta| offset.checked_add(delta))
                .ok_or(Error::StorageOutOfBounds)?;
            axis += 1;
        }
        dims.extend_from_slice(&self.dims()[axis..]);
        strides.extend_from_slice(&self.stride()[axis..]);
        Ok((Layout::new(Shape::from(dims), strides, offset)?, reverse))
    }
}

fn normalize_index(index: isize, size: usize) -> Result<usize> {
    let position = if index < 0 {
        size.checked_sub(index.unsigned_abs())
    } else {
        Some(index as usize)
    };
    position.filter(|&i| i < size).ok_or(Error::InvalidSlice {
        reason: "tensor index out of range",
    })
}

// Return the lowest selected index and the number of elements. A wider
// signed type accommodates both usize::MAX dimensions and the -1 sentinel
// for a reverse slice with no explicit stop.
fn normalize_slice(
    size: usize,
    start: Option<isize>,
    stop: Option<isize>,
    step: isize,
) -> Result<(usize, usize)> {
    if step == 0 {
        return Err(Error::ZeroSliceStep);
    }
    let size = size as i128;
    let lower = if step < 0 { -1 } else { 0 };
    let upper = size + lower;
    let bound = |value: isize| {
        let value = value as i128;
        let value = if value < 0 { size + value } else { value };
        value.clamp(lower, upper)
    };
    let (start, distance) = if step < 0 {
        let start = start.map_or(upper, bound);
        (start, start - stop.map_or(lower, bound))
    } else {
        let start = start.map_or(lower, bound);
        (start, stop.map_or(upper, bound) - start)
    };
    if distance <= 0 {
        return Ok((0, 0));
    }
    let count = (distance as usize).div_ceil(step.unsigned_abs());
    let first = if step < 0 {
        start as usize - (count - 1) * step.unsigned_abs()
    } else {
        start as usize
    };
    Ok((first, count))
}

impl Eager<[&Tensor; 1], &[TensorIndex]> for primitives::Slice {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], indices: &[TensorIndex]) -> Result<Self::Output> {
        if let [TensorIndex::Index(index)] = indices
            && let Some(&size) = this.dims().first()
        {
            return this.get(normalize_index(*index, size)?);
        }
        let (layout, reverse) = this.layout()?.slice_plan(indices)?;
        let view = this.with_shared_storage(layout)?;
        if reverse.is_empty() {
            Ok(view)
        } else {
            view.flip(&reverse)
        }
    }
}
