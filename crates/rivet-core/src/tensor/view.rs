use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::ShapeRule;
use crate::{Error, Layout, Result, Shape};

/// Match output dimensions against runs of input axes whose logical elements
/// are evenly spaced. A run may be split or merged, including at stride zero,
/// but an output axis cannot cross a gap between runs. Both shapes have the
/// same checked, nonzero element count. Singleton axes do not constrain strides.
fn reshape_strides(layout: &Layout, shape: &Shape) -> Option<Vec<usize>> {
    let mut axes = layout
        .dims()
        .iter()
        .copied()
        .zip(layout.stride().iter().copied())
        .rev()
        .filter(|&(dim, _)| dim > 1)
        .peekable();
    let mut strides = vec![0; shape.rank()];
    let mut end = shape.rank();
    while let Some((mut count, base)) = axes.next() {
        while let Some(&(dim, stride)) = axes.peek() {
            if count.checked_mul(base) != Some(stride) {
                break;
            }
            count *= dim;
            axes.next();
        }
        let mut used = 1usize;
        while end > 0 && (used < count || shape.dims()[end - 1] == 1) {
            end -= 1;
            strides[end] = used.checked_mul(base)?;
            used *= shape.dims()[end];
        }
        if used != count {
            return None;
        }
    }
    (end == 0).then_some(strides)
}

impl Tensor {
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        if self.dims().get(dim).copied() == Some(len) && start == 0 {
            return Ok(self.untracked_alias());
        }
        let output = self.share_layout(self.layout().narrow(dim, start, len)?);
        #[cfg(feature = "autograd")]
        let output = output.record_selection(self, |layout| {
            Ok((layout.narrow(dim, start, len)?, Vec::new()))
        })?;
        Ok(output)
    }

    /// Returns a view of the row at `index`, preserving all remaining strides.
    /// For a scalar, returns a clone of the handle regardless of the index.
    pub fn get(&self, index: usize) -> Result<Self> {
        let Some(&dim_size) = self.dims().first() else {
            return Ok(self.untracked_alias());
        };
        if index >= dim_size {
            return Err(Error::InvalidNarrow {
                dim: 0,
                start: index,
                len: 1,
                dim_size,
            });
        }

        let offset = self
            .layout()
            .start_offset()
            .checked_add(
                index
                    .checked_mul(self.stride()[0])
                    .ok_or(Error::StorageOutOfBounds)?,
            )
            .ok_or(Error::StorageOutOfBounds)?;
        let layout = Layout::new(
            Shape::from(self.dims()[1..].to_vec()),
            self.stride()[1..].to_vec(),
            offset,
        )?;
        let output = self.with_shared_storage(layout)?;
        #[cfg(feature = "autograd")]
        let output = output.record_selection(self, |layout| {
            Ok((layout.narrow(0, index, 1)?.squeeze(0)?, Vec::new()))
        })?;
        Ok(output)
    }

    /// Returns the slice at `index` on `dim`, removing that dimension.
    pub fn get_on_dim(&self, dim: usize, index: usize) -> Result<Self> {
        self.narrow(dim, index, 1)?.squeeze(dim)
    }

    pub fn transpose(&self, dim1: usize, dim2: usize) -> Result<Self> {
        let output = self.share_layout(self.layout().transpose(dim1, dim2)?);
        #[cfg(feature = "autograd")]
        let output = output.record_shape(self, || ShapeRule::Transpose(dim1, dim2))?;
        Ok(output)
    }

    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let output = self.with_shared_storage(self.layout().permute(dims)?)?;
        #[cfg(feature = "autograd")]
        let output = output.record_shape(self, || {
            let mut inverse = vec![0; dims.len()];
            for (i, &axis) in dims.iter().enumerate() {
                inverse[axis] = i;
            }
            ShapeRule::Permute(inverse)
        })?;
        Ok(output)
    }

    /// Swaps the last two dimensions.
    pub fn t(&self) -> Result<Self> {
        if self.rank() < 2 {
            return Err(Error::InvalidRank {
                expected: 2,
                actual: self.rank(),
            });
        }
        self.transpose(self.rank() - 2, self.rank() - 1)
    }

    pub fn broadcast_as<S>(&self, shape: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        let output = self.with_shared_storage(self.layout().broadcast_as(shape.into())?)?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || {
            use crate::autograd::{ArithmeticRule, VjpRule};
            Ok(VjpRule::Arithmetic(ArithmeticRule::Broadcast(
                self.shape().clone(),
            )))
        })?;
        Ok(output)
    }

    /// Internal value-only view for discrete predicates such as is_close.
    /// The temporary must never escape as a differentiable output.
    pub(super) fn broadcast_for_discrete(&self, shape: impl Into<Shape>) -> Result<Self> {
        self.with_shared_storage(self.layout().broadcast_as(shape.into())?)
    }

    /// Inserts broadcast dimensions on the left of the current shape.
    pub fn broadcast_left<S>(&self, left_shape: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        let mut dims = left_shape.into().into_dims();
        dims.extend_from_slice(self.dims());
        self.broadcast_as(dims)
    }

    /// Alias for [`Tensor::broadcast_as`].
    pub fn expand<S>(&self, shape: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        self.broadcast_as(shape)
    }

    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        let layout = self.layout().squeeze(dim)?;
        if layout == *self.layout() {
            Ok(self.untracked_alias())
        } else {
            self.reshape_layout(layout)
        }
    }

    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        self.reshape_layout(self.layout().unsqueeze(dim)?)
    }

    /// Reinterpret the same sequence of logical elements in another shape.
    pub(super) fn reshape_layout(&self, layout: Layout) -> Result<Self> {
        let output = self.with_shared_storage(layout)?;
        #[cfg(feature = "autograd")]
        let output = output.record_shape(self, || ShapeRule::Reshape(self.shape().clone()))?;
        Ok(output)
    }

    /// Reshape in logical row-major order, sharing storage whenever the
    /// current strides permit it. Otherwise copy into contiguous storage.
    pub fn reshape<S: Into<Shape>>(&self, shape: S) -> Result<Self> {
        self.reshape_impl(shape.into(), true)
    }

    /// Like [`Self::reshape`], with at most one `-1` inferred from the
    /// element count. A literal zero and `-1` together are ambiguous.
    pub fn reshape_infer(&self, shape: &[i128]) -> Result<Self> {
        self.reshape(Shape::infer(shape, self.elem_count())?)
    }

    /// Reshape without copying. Returns [`Error::IncompatibleView`] if the
    /// requested dimensions cannot represent the current logical order.
    pub fn view<S: Into<Shape>>(&self, shape: S) -> Result<Self> {
        self.reshape_impl(shape.into(), false)
    }

    /// Like [`Self::view`], with the inference rules of [`Self::reshape_infer`].
    pub fn view_infer(&self, shape: &[i128]) -> Result<Self> {
        self.view(Shape::infer(shape, self.elem_count())?)
    }

    fn reshape_impl(&self, shape: Shape, allow_copy: bool) -> Result<Self> {
        if &shape == self.shape() {
            return Ok(self.untracked_alias());
        }
        let elements = shape.checked_elem_count()?;
        if elements != self.elem_count() {
            return Err(Error::InvalidReshape {
                from: self.dims().to_vec(),
                to: shape.dims().to_vec(),
            });
        }
        if elements == 0 || self.is_contiguous() {
            return self.reshape_layout(Layout::contiguous_with_offset(
                shape,
                self.layout().start_offset(),
            ));
        }
        if let Some(strides) = reshape_strides(self.layout(), &shape) {
            return self.reshape_layout(Layout::new(shape, strides, self.layout().start_offset())?);
        }
        if !allow_copy {
            return Err(Error::IncompatibleView);
        }
        self.contiguous()?.view(shape)
    }

    /// Splits a dimension into at most `chunks` views with balanced sizes.
    pub fn chunk(&self, chunks: usize, dim: usize) -> Result<Vec<Self>> {
        check_untracked!("chunk", self);
        if chunks == 0 {
            return Err(Error::InvalidChunkCount { chunks });
        }
        let size = self.dim(dim)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(chunks.min(size))
            .map_err(|_| Error::ShapeElementCountOverflow)?;
        let chunk_size = size / chunks;
        let additional = size % chunks;
        let mut offset = 0usize;
        for index in 0..chunks.min(size) {
            let len = chunk_size + usize::from(index < additional);
            output.push(self.narrow(dim, offset, len)?);
            offset += len;
        }
        Ok(output)
    }

    /// Repeats the tensor according to per-dimension repeat counts.
    pub fn repeat<S>(&self, repeats: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        check_untracked!("repeat", self);
        let repeats = repeats.into().into_dims();
        let mut input = if self.rank() < repeats.len() {
            let mut shape = vec![1; repeats.len() - self.rank()];
            shape.extend_from_slice(self.dims());
            self.reshape(shape)?
        } else {
            self.untracked_alias()
        };

        // Check the final dimensions before allocating the list of repeated
        // references. In particular, a zero repeat can make the result empty
        // even when a preceding axis has a huge repeat count.
        let mut dims = input.dims().to_vec();
        for (length, &repeat) in dims.iter_mut().zip(&repeats) {
            *length = length
                .checked_mul(repeat)
                .ok_or(Error::ShapeElementCountOverflow)?;
        }
        let count = crate::shape::checked_element_count(&dims)?;
        if count == 0 {
            let empty = match repeats.iter().position(|&n| n == 0) {
                Some(dim) => input.narrow(dim, 0, 0)?,
                None => input,
            };
            return empty.reshape(dims);
        }
        if count
            .checked_mul(input.dtype().size_in_bytes())
            .is_none_or(|bytes| bytes > isize::MAX as usize)
            && repeats.iter().any(|&n| n > 1)
        {
            return Err(Error::ShapeElementCountOverflow);
        }
        for (dim, repeat) in repeats.into_iter().enumerate() {
            input = match repeat {
                1 => input,
                repeat => {
                    let mut copies = Vec::new();
                    copies
                        .try_reserve_exact(repeat)
                        .map_err(|_| Error::ShapeElementCountOverflow)?;
                    copies.resize(repeat, &input);
                    Self::cat(&copies, dim)?
                }
            };
        }
        Ok(input)
    }

    /// Rolls values along one dimension, wrapping values that cross an edge.
    pub fn roll(&self, shift: i32, dim: usize) -> Result<Self> {
        check_untracked!("roll", self);
        let size = self.dim(dim)?;
        if self.elem_count() == 0 {
            return Ok(self.untracked_alias());
        }
        let amount = shift.unsigned_abs() as usize % size;
        if amount == 0 {
            return Ok(self.untracked_alias());
        }
        let split = if shift < 0 { amount } else { size - amount };
        let first = self.narrow(dim, 0, split)?;
        let second = self.narrow(dim, split, size - split)?;
        Self::cat(&[&second, &first], dim)
    }

    fn flatten_range(&self, start: Option<usize>, end: Option<usize>) -> Result<Self> {
        if self.rank() == 0 {
            return self.reshape(1usize);
        }
        let start = start.unwrap_or(0);
        let end = end.unwrap_or(self.rank() - 1);
        self.dim(start)?;
        self.dim(end)?;
        if start >= end {
            return Ok(self.untracked_alias());
        }

        let mut dims = self.dims()[..start].to_vec();
        let flattened = crate::shape::checked_element_count(&self.dims()[start..=end])?;
        dims.push(flattened);
        dims.extend_from_slice(&self.dims()[end + 1..]);
        self.reshape(dims)
    }

    /// Flattens dimensions from `start_dim` through `end_dim`.
    pub fn flatten(&self, start_dim: usize, end_dim: usize) -> Result<Self> {
        self.flatten_range(Some(start_dim), Some(end_dim))
    }

    /// Flattens dimensions from the first dimension through `end_dim`.
    pub fn flatten_to(&self, end_dim: usize) -> Result<Self> {
        self.flatten_range(None, Some(end_dim))
    }

    /// Flattens dimensions from `start_dim` through the last dimension.
    pub fn flatten_from(&self, start_dim: usize) -> Result<Self> {
        self.flatten_range(Some(start_dim), None)
    }
}
