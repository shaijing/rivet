use crate::{Error, Result, checked_element_count};

/// Iterates logical row-major positions as offsets into the backing storage.
#[derive(Debug)]
pub struct StridedIndex<'a> {
    dims: &'a [usize],
    stride: &'a [usize],
    index: Vec<usize>,
    next_storage_index: usize,
    remaining: usize,
}

impl<'a> StridedIndex<'a> {
    pub fn new(dims: &'a [usize], stride: &'a [usize], start_offset: usize) -> Self {
        debug_assert_eq!(dims.len(), stride.len());
        Self {
            dims,
            stride,
            index: vec![0; dims.len()],
            next_storage_index: start_offset,
            remaining: checked_element_count(dims).unwrap_or(usize::MAX),
        }
    }

    pub fn from_layout(layout: impl Into<StridedLayoutRef<'a>>) -> Self {
        let layout = layout.into();
        Self::new(layout.dims(), layout.stride(), layout.start_offset())
    }
}

impl Iterator for StridedIndex<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }

        let current = self.next_storage_index;
        let mut advanced = false;
        let mut next = current;
        for ((index, &dim), &stride) in self.index.iter_mut().zip(self.dims).zip(self.stride).rev()
        {
            let next_index = *index + 1;
            if next_index < dim {
                *index = next_index;
                next += stride;
                advanced = true;
                break;
            }
            next -= *index * stride;
            *index = 0;
        }
        self.remaining -= 1;
        if advanced {
            self.next_storage_index = next;
        } else {
            self.next_storage_index = 0;
        }
        Some(current)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for StridedIndex<'_> {
    fn len(&self) -> usize {
        self.remaining
    }
}

impl std::iter::FusedIterator for StridedIndex<'_> {}

/// Borrowed element strides and offset. Construction checks rank without
/// allocating. Validate the addressed span before accessing a backing slice.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct StridedLayoutRef<'a> {
    dims: &'a [usize],
    stride: &'a [usize],
    start: usize,
}
impl<'a> StridedLayoutRef<'a> {
    pub fn new(dims: &'a [usize], stride: &'a [usize], start: usize) -> Result<Self> {
        if dims.len() != stride.len() {
            return Err(Error::BufferLength {
                expected: dims.len(),
                actual: stride.len(),
            });
        }
        Ok(Self {
            dims,
            stride,
            start,
        })
    }
    pub fn dims(self) -> &'a [usize] {
        self.dims
    }
    pub fn stride(self) -> &'a [usize] {
        self.stride
    }
    pub fn start_offset(self) -> usize {
        self.start
    }
    pub fn checked_elem_count(self) -> Result<usize> {
        checked_element_count(self.dims)
    }
    pub fn max_storage_offset(self) -> Option<usize> {
        // A zero dimension has no last index, so checked_sub also handles
        // empty layouts without computing the logical element count.
        self.dims().iter().zip(self.stride()).try_fold(
            self.start_offset(),
            |max_offset, (&dim, &stride)| {
                let span = dim.checked_sub(1)?.checked_mul(stride)?;
                max_offset.checked_add(span)
            },
        )
    }

    pub fn validate_for_storage(self, len: usize) -> Result<()> {
        if self.checked_elem_count()? == 0 {
            return Ok(());
        }
        let end = self.max_storage_offset();
        if end.is_some_and(|i| i < len) {
            Ok(())
        } else {
            Err(Error::StorageOutOfBounds)
        }
    }
    pub fn is_contiguous(self) -> bool {
        let mut step = 1usize;
        for (&n, &stride) in self.dims.iter().zip(self.stride).rev() {
            if n > 1 && stride != step {
                return false;
            }
            step = step.saturating_mul(n);
        }
        true
    }
    /// Half-open storage range for a contiguous view, if representable.
    /// Empty views always use `0..0` for slicing because their logical start
    /// offset may lie beyond the allocation after further view operations.
    pub fn contiguous_offsets(self) -> Option<(usize, usize)> {
        if !self.is_contiguous() {
            return None;
        }
        let len = self.checked_elem_count().ok()?;
        if len == 0 {
            return Some((0, 0));
        }
        Some((self.start_offset(), self.start_offset().checked_add(len)?))
    }

    /// Longest suffix with a constant element stride, restricted to axes
    /// at or after `first_axis`. Returns (split axis, run length, step).
    /// Callers have checked the shape product. Empty layouts yield no runs.
    pub fn strided_suffix(self, first_axis: usize) -> (usize, usize, usize) {
        let rank = self.dims().len();
        if self.dims().contains(&0) {
            return (rank, 1, 1);
        }
        let mut split = rank;
        let mut len = 1usize;
        let mut step = 1;
        for axis in (first_axis..rank).rev() {
            let dim = self.dims()[axis];
            if dim > 1 {
                if len == 1 {
                    step = self.stride()[axis];
                } else if len.checked_mul(step) != Some(self.stride()[axis]) {
                    break;
                }
                len = len.saturating_mul(dim);
            }
            split = axis;
        }
        (split, len, step)
    }

    /// Iterate the starting offsets of blocks spanning axes from `split` on.
    pub fn block_offsets(self, split: usize) -> StridedIndex<'a> {
        StridedIndex::new(
            &self.dims()[..split],
            &self.stride()[..split],
            self.start_offset(),
        )
    }

    pub fn strided_index(self) -> StridedIndex<'a> {
        StridedIndex::new(self.dims(), self.stride(), self.start_offset())
    }
}

/// A typed read-only view with a validated storage span.
#[derive(Clone, Copy, Debug)]
pub struct StridedBufferRef<'a, T> {
    values: &'a [T],
    layout: StridedLayoutRef<'a>,
}
impl<'a, T> StridedBufferRef<'a, T> {
    pub fn new(values: &'a [T], layout: impl Into<StridedLayoutRef<'a>>) -> Result<Self> {
        let layout = layout.into();
        layout.validate_for_storage(values.len())?;
        Ok(Self { values, layout })
    }
    pub fn layout(&self) -> StridedLayoutRef<'a> {
        self.layout
    }
    pub fn storage(&self) -> &'a [T] {
        self.values
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &'a T> + '_ {
        self.layout.strided_index().map(|i| &self.values[i])
    }
}
impl<'a, T: crate::BufferElement> StridedBufferRef<'a, T> {
    pub fn copy_to(&self, mut out: crate::BufferMut<'_, T>) -> Result<()> {
        if out.shape() != self.layout.dims() {
            return Err(Error::BufferShape {
                expected: self.layout.dims().to_vec(),
                actual: out.shape().to_vec(),
            });
        }
        if let Some((a, b)) = self.layout.contiguous_offsets() {
            out.as_mut_slice().copy_from_slice(&self.values[a..b]);
        } else {
            for (dst, src) in out.as_mut_slice().iter_mut().zip(self.iter()) {
                *dst = *src;
            }
        }
        Ok(())
    }
}
