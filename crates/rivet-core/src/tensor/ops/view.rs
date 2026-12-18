use crate::tensor::Tensor;
use crate::{Error, Layout, LayoutRef, Result, Shape};

crate::tensor::ops::define_ops! { View;
    106: Roll => Tensor::roll, Composite, Fixed(1) -> Tensor [shift, dim] => preserve, roll;
    279: Chunk => Tensor::chunk, View, Fixed(1) -> List [chunks, dim] => view, split;
    280: Repeat => Tensor::repeat, Composite, Fixed(1) -> Tensor [repeats] => view, repeat_sizes;
    284: Narrow => Tensor::narrow, View, Fixed(1) -> Tensor [dim, start, len] => view, narrow;
    286: Get => Tensor::get, View, Fixed(1) -> Tensor [index] => view, index;
    287: GetOnDim => Tensor::get_on_dim, View, Fixed(1) -> Tensor [dim, index] => view, index_axis;
    288: Squeeze => Tensor::squeeze, View, Fixed(1) -> Tensor [dim] => view, axis;
    290: Unsqueeze => Tensor::unsqueeze, View, Fixed(1) -> Tensor [dim] => view, insert_axis;
    291: Transpose => Tensor::transpose, View, Fixed(1) -> Tensor [dim1, dim2] => view, two_axes;
    292: Permute => Tensor::permute, View, Fixed(1) -> Tensor [dims] => view, axes;
    293: T => Tensor::t, View, Fixed(1) -> Tensor [] => view, unary;
    294: BroadcastAs => Tensor::broadcast_as aliases ["expand", "broadcast_to"], View, Fixed(1) -> Tensor [shape] => view, shape;
    295: BroadcastLeft => Tensor::broadcast_left, View, Fixed(1) -> Tensor [left_shape] => view, shape;
    297: Flatten => Tensor::flatten, Composite, Fixed(1) -> Tensor [start_dim, end_dim] => view, flatten_axes;
    299: FlattenFrom => Tensor::flatten_from, Composite, Fixed(1) -> Tensor [start_dim] => view, flatten_axis;
    300: FlattenTo => Tensor::flatten_to, Composite, Fixed(1) -> Tensor [end_dim] => view, flatten_axis;
    301: View => Tensor::view, View, Fixed(1) -> Tensor [shape] => view, shape;
    302: ViewInfer => Tensor::view_infer, View, Fixed(1) -> Tensor [shape] => view, infer_shape;
    303: Reshape => Tensor::reshape, Composite, Fixed(1) -> Tensor [shape] => view, shape;
    304: ReshapeInfer => Tensor::reshape_infer, Composite, Fixed(1) -> Tensor [shape] => view, infer_shape;
}

/// Match output dimensions against runs of input axes whose logical elements
/// are evenly spaced. A run may be split or merged, including at stride zero,
/// but an output axis cannot cross a gap between runs. Both shapes have the
/// same checked, nonzero element count. Singleton axes do not constrain strides.
fn reshape_strides(layout: LayoutRef<'_>, shape: &Shape) -> Option<Vec<usize>> {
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
        let _scope = defs::Narrow.enter();
        if self.dims().get(dim).copied() == Some(len) && start == 0 {
            return Ok(self.clone());
        }
        self.with_shared_storage(self.layout().narrow(dim, start, len)?)
    }

    /// Returns a view of the row at `index`, preserving all remaining strides.
    /// For a scalar, returns a clone of the handle regardless of the index.
    pub fn get(&self, index: usize) -> Result<Self> {
        let _scope = defs::Get.enter();
        let Some(&dim_size) = self.dims().first() else {
            return Ok(self.clone());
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
        self.with_shared_storage(layout)
    }

    /// Returns the slice at `index` on `dim`, removing that dimension.
    pub fn get_on_dim(&self, dim: usize, index: usize) -> Result<Self> {
        let _scope = defs::GetOnDim.enter();
        self.narrow(dim, index, 1)?.squeeze(dim)
    }

    pub fn transpose(&self, dim1: usize, dim2: usize) -> Result<Self> {
        let _scope = defs::Transpose.enter();
        self.with_shared_storage(self.layout().transpose(dim1, dim2)?)
    }

    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let _scope = defs::Permute.enter();
        self.with_shared_storage(self.layout().permute(dims)?)
    }

    /// Swaps the last two dimensions.
    pub fn t(&self) -> Result<Self> {
        let _scope = defs::T.enter();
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
        let _scope = defs::BroadcastAs.enter();
        self.with_shared_storage(self.layout().broadcast_as(shape.into())?)
    }

    /// Inserts broadcast dimensions on the left of the current shape.
    pub fn broadcast_left<S>(&self, left_shape: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        let _scope = defs::BroadcastLeft.enter();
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
        let _scope = defs::Squeeze.enter();
        let layout = self.layout().squeeze(dim)?;
        if layout.as_ref() == self.layout() {
            Ok(self.clone())
        } else {
            self.with_shared_storage(layout)
        }
    }

    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        let _scope = defs::Unsqueeze.enter();
        self.with_shared_storage(self.layout().unsqueeze(dim)?)
    }

    /// Reshape in logical row-major order, sharing storage whenever the
    /// current strides permit it. Otherwise copy into contiguous storage.
    pub fn reshape<S: Into<Shape>>(&self, shape: S) -> Result<Self> {
        let _scope = defs::Reshape.enter();
        self.reshape_impl(shape.into(), true)
    }

    /// Like [`Self::reshape`], with at most one `-1` inferred from the
    /// element count. A literal zero and `-1` together are ambiguous.
    pub fn reshape_infer(&self, shape: &[i128]) -> Result<Self> {
        let _scope = defs::ReshapeInfer.enter();
        self.reshape(Shape::infer(shape, self.elem_count())?)
    }

    /// Reshape without copying. Returns [`Error::IncompatibleView`] if the
    /// requested dimensions cannot represent the current logical order.
    pub fn view<S: Into<Shape>>(&self, shape: S) -> Result<Self> {
        let _scope = defs::View.enter();
        self.reshape_impl(shape.into(), false)
    }

    /// Like [`Self::view`], with the inference rules of [`Self::reshape_infer`].
    pub fn view_infer(&self, shape: &[i128]) -> Result<Self> {
        let _scope = defs::ViewInfer.enter();
        self.view(Shape::infer(shape, self.elem_count())?)
    }

    fn reshape_impl(&self, shape: Shape, allow_copy: bool) -> Result<Self> {
        if &shape == self.shape() {
            return Ok(self.clone());
        }
        let elements = shape.checked_elem_count()?;
        if elements != self.elem_count() {
            return Err(Error::InvalidReshape {
                from: self.dims().to_vec(),
                to: shape.dims().to_vec(),
            });
        }
        if elements == 0 || self.is_contiguous() {
            return self.with_shared_storage(Layout::contiguous_with_offset(
                shape,
                self.layout().start_offset(),
            ));
        }
        if let Some(strides) = reshape_strides(self.layout(), &shape) {
            return self.with_shared_storage(Layout::new(
                shape,
                strides,
                self.layout().start_offset(),
            )?);
        }
        if !allow_copy {
            return Err(Error::IncompatibleView);
        }
        self.contiguous()?.view(shape)
    }

    /// Splits a dimension into at most `chunks` views with balanced sizes.
    pub fn chunk(&self, chunks: usize, dim: usize) -> Result<Vec<Self>> {
        let _scope = defs::Chunk.enter();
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
        let _scope = defs::Repeat.enter();
        let repeats = repeats.into().into_dims();
        let mut input = if self.rank() < repeats.len() {
            let mut shape = vec![1; repeats.len() - self.rank()];
            shape.extend_from_slice(self.dims());
            self.reshape(shape)?
        } else {
            self.clone()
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
        let count = crate::tensor::checked_element_count(&dims)?;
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
        let _scope = defs::Roll.enter();
        let size = self.dim(dim)?;
        if self.elem_count() == 0 {
            return Ok(self.clone());
        }
        let amount = shift.unsigned_abs() as usize % size;
        if amount == 0 {
            return Ok(self.clone());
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
            return Ok(self.clone());
        }

        let mut dims = self.dims()[..start].to_vec();
        let flattened = crate::tensor::checked_element_count(&self.dims()[start..=end])?;
        dims.push(flattened);
        dims.extend_from_slice(&self.dims()[end + 1..]);
        self.reshape(dims)
    }

    /// Flattens dimensions from `start_dim` through `end_dim`.
    pub fn flatten(&self, start_dim: usize, end_dim: usize) -> Result<Self> {
        let _scope = defs::Flatten.enter();
        self.flatten_range(Some(start_dim), Some(end_dim))
    }

    /// Flattens dimensions from the first dimension through `end_dim`.
    pub fn flatten_to(&self, end_dim: usize) -> Result<Self> {
        let _scope = defs::FlattenTo.enter();
        self.flatten_range(None, Some(end_dim))
    }

    /// Flattens dimensions from `start_dim` through the last dimension.
    pub fn flatten_from(&self, start_dim: usize) -> Result<Self> {
        let _scope = defs::FlattenFrom.enter();
        self.flatten_range(Some(start_dim), None)
    }
}
