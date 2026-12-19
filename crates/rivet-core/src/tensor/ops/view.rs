use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{Error, Layout, LayoutRef, Result, Shape};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { View;
    106: Roll => Tensor::roll, Composite, Fixed(1) -> Tensor [shift, dim] => preserve jvp(Linear) ir(Roll "rivet.roll") lowering(Decomposition, cpu_all);
    279: Chunk => Tensor::chunk, View, Fixed(1) -> List [chunks, dim] => view jvp(Linear) ir(Split "rivet.chunk") lowering(Decomposition, cpu_all => split);
    280: Repeat => Tensor::repeat, Composite, Fixed(1) -> Tensor [repeats] => view jvp(Composite) ir(Repeats "rivet.repeat") lowering(Decomposition, cpu_all);
    284: Narrow => Tensor::narrow, View, Fixed(1) -> Tensor [dim, start, len] => view jvp(Linear) batch(Slice) ir(Narrow "rivet.narrow") lowering(StableHlo);
    286: Get => Tensor::get, View, Fixed(1) -> Tensor [index] => view jvp(Linear) batch(Slice) ir(Index "rivet.get") lowering(Decomposition, cpu_all);
    287: GetOnDim => Tensor::get_on_dim, View, Fixed(1) -> Tensor [dim, index] => view jvp(Linear) batch(Slice) ir(GetOnDim "rivet.get_on_dim") lowering(Decomposition, cpu_all);
    288: Squeeze => Tensor::squeeze, View, Fixed(1) -> Tensor [dim] => view jvp(Linear) batch(Reshape) ir(Axis "rivet.squeeze") lowering(StableHlo);
    290: Unsqueeze => Tensor::unsqueeze, View, Fixed(1) -> Tensor [dim] => view jvp(Linear) batch(Reshape) ir(Axis "rivet.unsqueeze") lowering(StableHlo);
    291: Transpose => Tensor::transpose, View, Fixed(1) -> Tensor [dim1, dim2] => view jvp(Linear) batch(Transpose) ir(TwoAxes "rivet.transpose") lowering(StableHlo);
    292: Permute => Tensor::permute, View, Fixed(1) -> Tensor [dims] => view jvp(Linear) batch(Transpose) ir(Dims "rivet.permute") lowering(StableHlo);
    293: T => Tensor::t, View, Fixed(1) -> Tensor [] => view jvp(Linear) batch(Transpose) ir(Plain "rivet.t") lowering(StableHlo);
    294: BroadcastAs => Tensor::broadcast_as aliases ["expand", "broadcast_to"], View, Fixed(1) -> Tensor [shape] => view jvp(Linear) batch(Reshape) ir(ShapeArg "rivet.broadcast_as") lowering(StableHlo);
    295: BroadcastLeft => Tensor::broadcast_left, View, Fixed(1) -> Tensor [left_shape] => view jvp(Linear) batch(Reshape) ir(ShapeArg "rivet.broadcast_left") lowering(StableHlo);
    297: Flatten => Tensor::flatten, Composite, Fixed(1) -> Tensor [start_dim, end_dim] => view eager(shared all) host(all) jvp(Linear) batch(Reshape) ir(TwoAxes "rivet.flatten") lowering(StableHlo);
    299: FlattenFrom => Tensor::flatten_from, Composite, Fixed(1) -> Tensor [start_dim] => view eager(shared all) host(all) jvp(Linear) batch(Reshape) ir(Axis "rivet.flatten_from") lowering(StableHlo);
    300: FlattenTo => Tensor::flatten_to, Composite, Fixed(1) -> Tensor [end_dim] => view eager(shared all) host(all) jvp(Linear) batch(Reshape) ir(Axis "rivet.flatten_to") lowering(StableHlo);
    301: View => Tensor::view, View, Fixed(1) -> Tensor [shape] => view jvp(Linear) batch(Reshape) ir(ShapeArg "rivet.view") lowering(StableHlo);
    302: ViewInfer => Tensor::view_infer, View, Fixed(1) -> Tensor [shape] => view jvp(Linear) batch(Reshape) ir(InferShape "rivet.view_infer") lowering(StableHlo);
    303: Reshape => Tensor::reshape, Composite, Fixed(1) -> Tensor [shape] => view eager(shared all) host(all) jvp(Linear) batch(Reshape) ir(ShapeArg "rivet.reshape") lowering(StableHlo);
    304: ReshapeInfer => Tensor::reshape_infer, Composite, Fixed(1) -> Tensor [shape] => view eager(shared all) host(all) jvp(Linear) batch(Reshape) ir(InferShape "rivet.reshape_infer") lowering(StableHlo);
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
        bind(primitives::Narrow, [self], (dim, start, len))
    }

    /// Returns a view of the row at `index`, preserving all remaining strides.
    /// For a scalar, returns a clone of the handle regardless of the index.
    pub fn get(&self, index: usize) -> Result<Self> {
        bind(primitives::Get, [self], index)
    }

    /// Returns the slice at `index` on `dim`, removing that dimension.
    pub fn get_on_dim(&self, dim: usize, index: usize) -> Result<Self> {
        bind(primitives::GetOnDim, [self], (dim, index))
    }

    pub fn transpose(&self, dim1: usize, dim2: usize) -> Result<Self> {
        bind(primitives::Transpose, [self], (dim1, dim2))
    }

    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        bind(primitives::Permute, [self], dims)
    }

    /// Swaps the last two dimensions.
    pub fn t(&self) -> Result<Self> {
        bind(primitives::T, [self], ())
    }

    pub fn broadcast_as<S>(&self, shape: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        bind(primitives::BroadcastAs, [self], shape)
    }

    /// Inserts broadcast dimensions on the left of the current shape.
    pub fn broadcast_left<S>(&self, left_shape: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        bind(primitives::BroadcastLeft, [self], left_shape)
    }

    /// Alias for [`Tensor::broadcast_as`].
    pub fn expand<S>(&self, shape: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        self.broadcast_as(shape)
    }

    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        bind(primitives::Squeeze, [self], dim)
    }

    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        bind(primitives::Unsqueeze, [self], dim)
    }

    /// Reshape in logical row-major order, sharing storage whenever the
    /// current strides permit it. Otherwise copy into contiguous storage.
    pub fn reshape<S: Into<Shape>>(&self, shape: S) -> Result<Self> {
        bind(primitives::Reshape, [self], shape)
    }

    /// Like [`Self::reshape`], with at most one `-1` inferred from the
    /// element count. A literal zero and `-1` together are ambiguous.
    pub fn reshape_infer(&self, shape: &[i128]) -> Result<Self> {
        bind(primitives::ReshapeInfer, [self], shape)
    }

    /// Reshape without copying. Returns [`Error::IncompatibleView`] if the
    /// requested dimensions cannot represent the current logical order.
    pub fn view<S: Into<Shape>>(&self, shape: S) -> Result<Self> {
        bind(primitives::View, [self], shape)
    }

    /// Like [`Self::view`], with the inference rules of [`Self::reshape_infer`].
    pub fn view_infer(&self, shape: &[i128]) -> Result<Self> {
        bind(primitives::ViewInfer, [self], shape)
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
                self.layout()?.start_offset(),
            ));
        }
        if let Some(strides) = reshape_strides(self.layout()?, &shape) {
            return self.with_shared_storage(Layout::new(
                shape,
                strides,
                self.layout()?.start_offset(),
            )?);
        }
        if !allow_copy {
            return Err(Error::IncompatibleView);
        }
        self.contiguous()?.view(shape)
    }

    /// Splits a dimension into at most `chunks` views with balanced sizes.
    pub fn chunk(&self, chunks: usize, dim: usize) -> Result<Vec<Self>> {
        bind(primitives::Chunk, [self], (chunks, dim))
    }

    /// Repeats the tensor according to per-dimension repeat counts.
    pub fn repeat<S>(&self, repeats: S) -> Result<Self>
    where
        S: Into<Shape>,
    {
        bind(primitives::Repeat, [self], repeats)
    }

    /// Rolls values along one dimension, wrapping values that cross an edge.
    pub fn roll(&self, shift: i32, dim: usize) -> Result<Self> {
        bind(primitives::Roll, [self], (shift, dim))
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
        bind(primitives::Flatten, [self], (start_dim, end_dim))
    }

    /// Flattens dimensions from the first dimension through `end_dim`.
    pub fn flatten_to(&self, end_dim: usize) -> Result<Self> {
        bind(primitives::FlattenTo, [self], end_dim)
    }

    /// Flattens dimensions from `start_dim` through the last dimension.
    pub fn flatten_from(&self, start_dim: usize) -> Result<Self> {
        bind(primitives::FlattenFrom, [self], start_dim)
    }
}

impl Eager<[&Tensor; 1], (usize, usize, usize)> for primitives::Narrow {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, start, len): (usize, usize, usize),
    ) -> Result<Self::Output> {
        if this.dims().get(dim).copied() == Some(len) && start == 0 {
            return Ok(this.clone());
        }
        this.with_shared_storage(this.layout()?.narrow(dim, start, len)?)
    }
}

impl Eager<[&Tensor; 1], usize> for primitives::Get {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], index: usize) -> Result<Self::Output> {
        let Some(&dim_size) = this.dims().first() else {
            return Ok(this.clone());
        };
        if index >= dim_size {
            return Err(Error::InvalidNarrow {
                dim: 0,
                start: index,
                len: 1,
                dim_size,
            });
        }

        let offset = this
            .layout()?
            .start_offset()
            .checked_add(
                index
                    .checked_mul(this.stride()?[0])
                    .ok_or(Error::StorageOutOfBounds)?,
            )
            .ok_or(Error::StorageOutOfBounds)?;
        let layout = Layout::new(
            Shape::from(this.dims()[1..].to_vec()),
            this.stride()?[1..].to_vec(),
            offset,
        )?;
        this.with_shared_storage(layout)
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::GetOnDim {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, index): (usize, usize)) -> Result<Self::Output> {
        this.narrow(dim, index, 1)?.squeeze(dim)
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::Transpose {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim1, dim2): (usize, usize)) -> Result<Self::Output> {
        this.with_shared_storage(this.layout()?.transpose(dim1, dim2)?)
    }
}

impl Eager<[&Tensor; 1], &[usize]> for primitives::Permute {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], dims: &[usize]) -> Result<Self::Output> {
        this.with_shared_storage(this.layout()?.permute(dims)?)
    }
}

impl Eager<[&Tensor; 1], ()> for primitives::T {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        if this.rank() < 2 {
            return Err(Error::InvalidRank {
                expected: 2,
                actual: this.rank(),
            });
        }
        this.transpose(this.rank() - 2, this.rank() - 1)
    }
}

impl<S: Into<Shape>> Eager<[&Tensor; 1], S> for primitives::BroadcastAs {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], shape: S) -> Result<Self::Output> {
        this.with_shared_storage(this.layout()?.broadcast_as(shape.into())?)
    }
}

impl<S: Into<Shape>> Eager<[&Tensor; 1], S> for primitives::BroadcastLeft {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], left_shape: S) -> Result<Self::Output> {
        let mut dims = left_shape.into().into_dims();
        dims.extend_from_slice(this.dims());
        this.broadcast_as(dims)
    }
}

impl Eager<[&Tensor; 1], usize> for primitives::Squeeze {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], dim: usize) -> Result<Self::Output> {
        let layout = this.layout()?.squeeze(dim)?;
        if layout.as_ref() == this.layout()? {
            Ok(this.clone())
        } else {
            this.with_shared_storage(layout)
        }
    }
}

impl Eager<[&Tensor; 1], usize> for primitives::Unsqueeze {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], dim: usize) -> Result<Self::Output> {
        this.with_shared_storage(this.layout()?.unsqueeze(dim)?)
    }
}

impl<S: Into<Shape>> Eager<[&Tensor; 1], S> for primitives::Reshape {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], shape: S) -> Result<Self::Output> {
        this.reshape_impl(shape.into(), true)
    }
}

impl Eager<[&Tensor; 1], &[i128]> for primitives::ReshapeInfer {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], shape: &[i128]) -> Result<Self::Output> {
        this.reshape(Shape::infer(shape, this.elem_count())?)
    }
}

impl<S: Into<Shape>> Eager<[&Tensor; 1], S> for primitives::View {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], shape: S) -> Result<Self::Output> {
        this.reshape_impl(shape.into(), false)
    }
}

impl Eager<[&Tensor; 1], &[i128]> for primitives::ViewInfer {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], shape: &[i128]) -> Result<Self::Output> {
        this.view(Shape::infer(shape, this.elem_count())?)
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::Chunk {
    type Output = Vec<Tensor>;

    fn eager(self, [this]: [&Tensor; 1], (chunks, dim): (usize, usize)) -> Result<Self::Output> {
        if chunks == 0 {
            return Err(Error::InvalidChunkCount { chunks });
        }
        let size = this.dim(dim)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(chunks.min(size))
            .map_err(|_| Error::ShapeElementCountOverflow)?;
        let chunk_size = size / chunks;
        let additional = size % chunks;
        let mut offset = 0usize;
        for index in 0..chunks.min(size) {
            let len = chunk_size + usize::from(index < additional);
            output.push(this.narrow(dim, offset, len)?);
            offset += len;
        }
        Ok(output)
    }
}

impl<S: Into<Shape>> Eager<[&Tensor; 1], S> for primitives::Repeat {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], repeats: S) -> Result<Self::Output> {
        let repeats = repeats.into().into_dims();
        let mut input = if this.rank() < repeats.len() {
            let mut shape = vec![1; repeats.len() - this.rank()];
            shape.extend_from_slice(this.dims());
            this.reshape(shape)?
        } else {
            this.clone()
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
                    Tensor::cat(&copies, dim)?
                }
            };
        }
        Ok(input)
    }
}

impl Eager<[&Tensor; 1], (i32, usize)> for primitives::Roll {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (shift, dim): (i32, usize)) -> Result<Self::Output> {
        let size = this.dim(dim)?;
        if this.elem_count() == 0 {
            return Ok(this.clone());
        }
        let amount = shift.unsigned_abs() as usize % size;
        if amount == 0 {
            return Ok(this.clone());
        }
        let split = if shift < 0 { amount } else { size - amount };
        let first = this.narrow(dim, 0, split)?;
        let second = this.narrow(dim, split, size - split)?;
        Tensor::cat(&[&second, &first], dim)
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::Flatten {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (start_dim, end_dim): (usize, usize),
    ) -> Result<Self::Output> {
        this.flatten_range(Some(start_dim), Some(end_dim))
    }
}

impl Eager<[&Tensor; 1], usize> for primitives::FlattenTo {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], end_dim: usize) -> Result<Self::Output> {
        this.flatten_range(None, Some(end_dim))
    }
}

impl Eager<[&Tensor; 1], usize> for primitives::FlattenFrom {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], start_dim: usize) -> Result<Self::Output> {
        this.flatten_range(Some(start_dim), None)
    }
}
