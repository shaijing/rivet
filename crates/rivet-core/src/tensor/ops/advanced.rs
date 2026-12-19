use crate::tensor::ops::Eager;
use crate::tensor::ops::internal_kernel::{coordinate, select, update};
use crate::tensor::{Tensor, TensorIndex, axis::resolve};
use crate::{DType, Error, Layout, LayoutRef, PjrtStorage, Result, Shape, TensorElement};
use crate::{bind, primitives};
use std::ops::Range;

crate::tensor::ops::define_ops! { Advanced;
    90: Split => Tensor::split, View, Fixed(1) -> List [size, dim] => view, NoKernel jvp(Linear) ir(Split "rivet.split") lowering(Decomposition, cpu => split);
    91: SplitWithSizes => Tensor::split_with_sizes, View, Fixed(1) -> List [sizes, dim] => view, NoKernel jvp(Linear) ir(SplitSizes "rivet.split_with_sizes") lowering(Decomposition, cpu => split);
    92: MoveDim => Tensor::movedim, View, Fixed(1) -> Tensor [source, destination] => view, NoKernel jvp(Composite) ir(MoveDim "rivet.movedim") lowering(StableHlo, cpu);
    93: MoveDims => Tensor::movedims, View, Fixed(1) -> Tensor [source, destination] => view, NoKernel jvp(Composite) ir(MoveDims "rivet.movedims") lowering(StableHlo, cpu);
    94: SwapDims => Tensor::swap_dims, View, Fixed(1) -> Tensor [a, b] => view, NoKernel jvp(Linear) ir(TwoAxes "rivet.swap_dims") lowering(StableHlo, cpu);
    95: SqueezeDims => Tensor::squeeze_dims, View, Fixed(1) -> Tensor [dims] => view, NoKernel jvp(Linear) ir(SignedDims "rivet.squeeze_dims") lowering(StableHlo, cpu);
    96: UnsqueezeDims => Tensor::unsqueeze_dims, View, Fixed(1) -> Tensor [dims] => view, NoKernel jvp(Linear) ir(SignedDims "rivet.unsqueeze_dims") lowering(StableHlo, cpu);
    97: SliceAssign => Tensor::slice_assign, Kernel, Fixed(2) -> Tensor [indices] => preserve, Structured jvp(Custom) jet(Linear) ir(Slice "rivet.slice_assign") lowering(Decomposition shared(all) => index_order);
    98: SliceFill => Tensor::slice_fill, Kernel, Fixed(1) -> Tensor [indices, value] => preserve, Structured jvp(Custom) jet(Linear) ir(SliceFill "rivet.slice_fill") lowering(Decomposition shared(all) => index_order);
    99: Take => Tensor::take, Composite, Fixed(2) -> Tensor [dim] => indexing, NoKernel jvp(Custom) jet(Linear) ir(Axis "rivet.take") lowering(Decomposition shared(all) => index_order);
    100: GatherNd => Tensor::gather_nd, Kernel, Fixed(2) -> Tensor [] => indexing, Structured jvp(Custom) jet(Linear) ir(Plain "rivet.gather_nd") lowering(Decomposition shared(all) => index_order);
    101: ScatterNd => Tensor::scatter_nd, Kernel, Fixed(3) -> Tensor [add] => indexing, Structured jvp(Custom) jet(Linear) ir(ScatterNd "rivet.scatter_nd") lowering(Decomposition shared(all) => index_order);
    102: SelectAssign => Tensor::select_assign, Kernel, Fixed(3) -> Tensor [dim] => indexing, Structured jvp(Custom) jet(Linear) ir(Axis "rivet.select_assign") lowering(Decomposition shared(all) => index_order);
    103: RepeatDim => Tensor::repeat_dim, Composite, Fixed(1) -> Tensor [dim, times] => view, NoKernel jvp(Linear) ir(RepeatDim "rivet.repeat_dim") lowering(Decomposition, cpu);
    104: RepeatInterleave => Tensor::repeat_interleave, Composite, Fixed(1) -> Tensor [repeats, dim] => view, NoKernel jvp(Linear) ir(Split "rivet.repeat_interleave") lowering(Decomposition, cpu);
    105: IterDim => Tensor::iter_dim, View, Fixed(1) -> Iterator [dim] => view, NoKernel jvp(Composite);
    107: RollDims => Tensor::roll_dims, Composite, Fixed(1) -> Tensor [shifts, dims] => preserve, NoKernel jvp(Linear) ir(RollDims "rivet.roll_dims") lowering(Decomposition, cpu);
    108: AdvancedIndex => Tensor::advanced_index, Composite, Variadic(1) -> Tensor [indices] => indexing, NoKernel jvp(Custom) jet(Linear) ir(Advanced "rivet.advanced_index") lowering(Decomposition shared(all) => index_order);
    281: RepeatInterleaveCounts => Tensor::repeat_interleave_counts, Kernel, Fixed(2) -> Tensor [dim] => view, Structured jvp(Custom) jet(Linear) ir(Axis "rivet.repeat_interleave_counts") lowering(Decomposition shared(all) => index_order);
}

/// Mix basic slice components with broadcastable integer tensor coordinates.
/// A single U8 tensor is a mask, as in [`Tensor::mask_select`].
#[derive(Clone, Copy, Debug)]
pub enum AdvancedIndex<'a> {
    Basic(TensorIndex),
    Tensor(&'a Tensor),
}

/// Lazy length-one views along one dimension.
#[derive(Debug)]
pub struct TensorDimIter {
    input: Tensor,
    dim: usize,
    range: Range<usize>,
}

impl Iterator for TensorDimIter {
    type Item = Result<Tensor>;
    fn next(&mut self) -> Option<Self::Item> {
        self.range.next().map(|i| self.input.narrow(self.dim, i, 1))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.range.size_hint()
    }
}

impl ExactSizeIterator for TensorDimIter {}
impl std::iter::FusedIterator for TensorDimIter {}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidIndexing { reason }
}

impl Tensor {
    /// Split into views of at most `size` elements along `dim`.
    pub fn split(&self, size: usize, dim: usize) -> Result<Vec<Self>> {
        bind(primitives::Split, [self], (size, dim))
    }

    /// Split using exact lengths. Zero-length sections remain present.
    pub fn split_with_sizes(&self, sizes: &[usize], dim: usize) -> Result<Vec<Self>> {
        bind(primitives::SplitWithSizes, [self], (sizes, dim))
    }

    pub fn swap_dims(&self, a: usize, b: usize) -> Result<Self> {
        bind(primitives::SwapDims, [self], (a, b))
    }

    pub fn movedim(&self, source: isize, destination: isize) -> Result<Self> {
        bind(primitives::MoveDim, [self], (source, destination))
    }

    /// Place selected axes at their final positions while preserving the
    /// relative order of every unselected axis.
    pub fn movedims(&self, source: &[isize], destination: &[isize]) -> Result<Self> {
        bind(primitives::MoveDims, [self], (source, destination))
    }

    /// Remove selected singleton axes, ignoring nonsingleton axes.
    pub fn squeeze_dims(&self, dims: &[isize]) -> Result<Self> {
        bind(primitives::SqueezeDims, [self], dims)
    }

    /// Insert singleton axes at positions relative to the final output rank.
    pub fn unsqueeze_dims(&self, dims: &[isize]) -> Result<Self> {
        bind(primitives::UnsqueezeDims, [self], dims)
    }

    pub fn iter_dim(&self, dim: usize) -> Result<TensorDimIter> {
        bind(primitives::IterDim, [self], dim)
    }

    /// Tile complete slices along one axis.
    pub fn repeat_dim(&self, dim: usize, times: usize) -> Result<Self> {
        bind(primitives::RepeatDim, [self], (dim, times))
    }

    /// Repeat each element consecutively along one axis.
    pub fn repeat_interleave(&self, repeats: usize, dim: usize) -> Result<Self> {
        bind(primitives::RepeatInterleave, [self], (repeats, dim))
    }

    // Insert the repetition axis before the source axis for tiles and
    // after it for interleaving. Keep it zero-strided until the final copy.
    fn repeat_axis(&self, repeats: usize, dim: usize, insert: usize) -> Result<Self> {
        let n = self.dim(dim)?;
        if repeats == 1 {
            return Ok(self.clone());
        }
        let mut shape = self.dims().to_vec();
        shape[dim] = n
            .checked_mul(repeats)
            .ok_or(Error::ShapeElementCountOverflow)?;
        let mut expanded = self.dims().to_vec();
        expanded.insert(insert, repeats);
        self.unsqueeze(insert)?
            .broadcast_as(expanded)?
            .force_contiguous()?
            .view(shape)
    }

    /// A separate nonnegative repetition count for each slice of `dim`.
    pub fn repeat_interleave_counts(&self, counts: &Self, dim: usize) -> Result<Self> {
        bind(primitives::RepeatInterleaveCounts, [self, counts], dim)
    }

    /// Circular shifts on distinct signed axes, applied in input order.
    pub fn roll_dims(&self, shifts: &[i32], dims: &[isize]) -> Result<Self> {
        bind(primitives::RollDims, [self], (shifts, dims))
    }

    fn check_indices(&self, indices: &Self, op: &'static str) -> Result<()> {
        if !self.device().same_device(indices.device()) {
            return Err(Error::DeviceMismatch);
        }
        if !indices.dtype().is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op,
                dtype: indices.dtype(),
            });
        }
        Ok(())
    }

    fn check_update(&self, source: &Self) -> Result<()> {
        if self.dtype() != source.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: source.dtype(),
            });
        }
        if !self.device().same_device(source.device()) {
            return Err(Error::DeviceMismatch);
        }
        Ok(())
    }

    /// Assign a broadcast source to the selected region of an independent,
    /// row-major copy. Destination offsets refer to the copy's layout.
    pub fn slice_assign(&self, indices: &[TensorIndex], source: &Self) -> Result<Self> {
        bind(primitives::SliceAssign, [self, source], indices)
    }

    /// Fill a basic slice without modifying the original allocation.
    pub fn slice_fill<T: TensorElement>(&self, indices: &[TensorIndex], value: T) -> Result<Self> {
        bind(primitives::SliceFill, [self], (indices, value))
    }

    fn updated(
        &self,
        offsets: impl Iterator<Item = Result<usize>>,
        source: &Self,
        add: bool,
    ) -> Result<Self> {
        update(self, offsets, source, add)
    }

    /// Replace one axis with all dimensions of a nonnegative integer index tensor.
    pub fn take(&self, indexes: &Self, dim: usize) -> Result<Self> {
        bind(primitives::Take, [self, indexes], dim)
    }

    /// Assign whole slices selected by a vector. The last duplicate wins.
    pub fn select_assign(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        bind(primitives::SelectAssign, [self, indexes, source], dim)
    }
}

// Numeric index arrays broadcast across one shared block of output axes.
// The remaining axes retain their basic-view strides. Every cursor advances
// in the same row-major order, so offsets never need an output-sized buffer.
struct Column<'a> {
    data: &'a PjrtStorage,
    layout: Layout,
    size: usize,
    step: usize,
}

struct Selection<'a> {
    base: Layout,
    columns: Vec<Column<'a>>,
}

impl<'a> Selection<'a> {
    fn new(
        layout: LayoutRef<'_>,
        arrays: &[(usize, &'a Tensor)],
        batch: &Shape,
        insert: usize,
    ) -> Result<Self> {
        let mut dims = layout.dims().to_vec();
        let mut strides = layout.stride().to_vec();
        for &(axis, _) in arrays.iter().rev() {
            dims.remove(axis);
            strides.remove(axis);
        }
        dims.splice(insert..insert, batch.dims().iter().copied());
        strides.splice(insert..insert, std::iter::repeat_n(0, batch.rank()));
        let base = Layout::new(Shape::from(dims), strides, layout.start_offset())?;
        let len = base.as_ref().checked_elem_count()?;
        let mut columns = Vec::with_capacity(arrays.len());
        for &(axis, tensor) in arrays {
            let size = layout.dims()[axis];
            if len != 0 && size == 0 {
                return Err(invalid("cannot index an empty axis"));
            }
            let source = tensor.layout()?.broadcast_as(batch)?;
            let mut strides = vec![0; base.dims().len()];
            strides[insert..insert + batch.rank()].copy_from_slice(source.stride());
            columns.push(Column {
                data: tensor.storage()?,
                layout: Layout::new(base.shape().clone(), strides, source.start_offset())?,
                size,
                step: layout.stride()[axis],
            });
        }
        Ok(Self { base, columns })
    }

    fn offsets(
        &self,
        op: &'static str,
        signed: bool,
    ) -> impl ExactSizeIterator<Item = Result<usize>> + '_ {
        let mut columns = self
            .columns
            .iter()
            .map(|column| (column, column.layout.as_ref().strided_index()))
            .collect::<Vec<_>>();
        self.base.as_ref().strided_index().map(move |base| {
            let mut offset = base;
            for (column, positions) in &mut columns {
                let pos = positions.next().ok_or(Error::StorageOutOfBounds)?;
                let value = coordinate(column.data, pos)?;
                let size = column.size;
                let index = if value < 0 {
                    if !signed {
                        return Err(Error::NegativeIndex { op, value });
                    }
                    usize::try_from(value.unsigned_abs())
                        .ok()
                        .and_then(|n| size.checked_sub(n))
                } else {
                    usize::try_from(value).ok()
                }
                .ok_or(Error::InvalidSlice {
                    reason: "tensor index out of range",
                })?;
                if index >= size {
                    return Err(Error::InvalidIndex { op, index, size });
                }
                // Each selected axis contributes a valid term of the source
                // layout's prevalidated storage span.
                offset += index * column.step;
            }
            Ok(offset)
        })
    }
}

impl Tensor {
    fn nd_columns(&self, indexes: &Self, op: &'static str) -> Result<(Shape, Vec<Self>)> {
        self.check_indices(indexes, op)?;
        let (&depth, prefix) = indexes.dims().split_last().ok_or(Error::InvalidRank {
            expected: 1,
            actual: 0,
        })?;
        if depth > self.rank() {
            return Err(invalid("coordinate depth exceeds input rank"));
        }
        let columns = (0..depth)
            .map(|i| indexes.get_on_dim(prefix.len(), i))
            .collect::<Result<_>>()?;
        Ok((Shape::from(prefix), columns))
    }

    /// Select tuples of nonnegative leading-axis coordinates. For indexes
    /// shaped `[..., K]`, return `[..., input.dims()[K..]]`.
    pub fn gather_nd(&self, indexes: &Self) -> Result<Self> {
        bind(primitives::GatherNd, [self, indexes], ())
    }

    /// Update the regions read by `gather_nd`, broadcasting the source to
    /// that shape. Duplicate coordinates are processed in logical order.
    pub fn scatter_nd(&self, indexes: &Self, source: &Self, add: bool) -> Result<Self> {
        bind(primitives::ScatterNd, [self, indexes, source], add)
    }

    /// Apply basic keys and integer tensor indexing. Integer arrays broadcast
    /// together. Consecutive advanced components insert the broadcast shape
    /// at their position. Separated components move it to the front.
    pub fn advanced_index(&self, indices: &[AdvancedIndex<'_>]) -> Result<Self> {
        bind(primitives::AdvancedIndex, (self, indices), ())
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::Split {
    type Output = Vec<Tensor>;

    fn eager(self, [this]: [&Tensor; 1], (size, dim): (usize, usize)) -> Result<Self::Output> {
        let n = this.dim(dim)?;
        if size == 0 {
            return Err(invalid("split size must be positive"));
        }
        let mut parts = Vec::new();
        parts
            .try_reserve_exact(n.div_ceil(size))
            .map_err(|_| Error::ShapeElementCountOverflow)?;
        for start in (0..n).step_by(size) {
            parts.push(this.narrow(dim, start, size.min(n - start))?);
        }
        Ok(parts)
    }
}

impl Eager<[&Tensor; 1], (&[usize], usize)> for primitives::SplitWithSizes {
    type Output = Vec<Tensor>;

    fn eager(self, [this]: [&Tensor; 1], (sizes, dim): (&[usize], usize)) -> Result<Self::Output> {
        let n = this.dim(dim)?;
        let sum = sizes
            .iter()
            .try_fold(0usize, |a, b| a.checked_add(*b))
            .ok_or(Error::ShapeElementCountOverflow)?;
        if sum != n {
            return Err(Error::ShapeMismatch {
                expected: n,
                actual: sum,
            });
        }
        let mut offset = 0;
        sizes
            .iter()
            .map(|&size| {
                let part = this.narrow(dim, offset, size)?;
                offset += size;
                Ok(part)
            })
            .collect()
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::SwapDims {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (a, b): (usize, usize)) -> Result<Self::Output> {
        this.transpose(a, b)
    }
}

impl Eager<[&Tensor; 1], (isize, isize)> for primitives::MoveDim {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (source, destination): (isize, isize),
    ) -> Result<Self::Output> {
        this.movedims(&[source], &[destination])
    }
}

impl Eager<[&Tensor; 1], (&[isize], &[isize])> for primitives::MoveDims {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (source, destination): (&[isize], &[isize]),
    ) -> Result<Self::Output> {
        if source.len() != destination.len() {
            return Err(invalid("movedim requires matching axis counts"));
        }
        let source = this.normalize_axes(source)?;
        let destination = this.normalize_axes(destination)?;
        let mut order = vec![None; this.rank()];
        let mut moved = vec![false; this.rank()];
        for (src, dst) in source.into_iter().zip(destination) {
            order[dst] = Some(src);
            moved[src] = true;
        }
        let mut remaining = (0..this.rank()).filter(|&i| !moved[i]);
        let axes = order
            .into_iter()
            .map(|axis| {
                axis.or_else(|| remaining.next())
                    .expect("validated permutation")
            })
            .collect::<Vec<_>>();
        this.permute(&axes)
    }
}

impl Eager<[&Tensor; 1], &[isize]> for primitives::SqueezeDims {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], dims: &[isize]) -> Result<Self::Output> {
        let mut axes = this.normalize_axes(dims)?;
        axes.sort_unstable();
        axes.into_iter()
            .rev()
            .try_fold(this.clone(), |tensor, axis| tensor.squeeze(axis))
    }
}

impl Eager<[&Tensor; 1], &[isize]> for primitives::UnsqueezeDims {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], dims: &[isize]) -> Result<Self::Output> {
        let rank = this
            .rank()
            .checked_add(dims.len())
            .ok_or(Error::ShapeElementCountOverflow)?;
        let mut axes = dims
            .iter()
            .map(|&axis| resolve(axis, rank))
            .collect::<Result<Vec<_>>>()?;
        axes.sort_unstable();
        if let Some(pair) = axes.windows(2).find(|p| p[0] == p[1]) {
            return Err(Error::DuplicateAxis { dim: pair[0] });
        }
        axes.into_iter()
            .try_fold(this.clone(), |tensor, axis| tensor.unsqueeze(axis))
    }
}

impl Eager<[&Tensor; 1], usize> for primitives::IterDim {
    type Output = TensorDimIter;

    fn eager(self, [this]: [&Tensor; 1], dim: usize) -> Result<Self::Output> {
        Ok(TensorDimIter {
            input: this.clone(),
            dim,
            range: 0..this.dim(dim)?,
        })
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::RepeatDim {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (dim, times): (usize, usize)) -> Result<Self::Output> {
        this.repeat_axis(times, dim, dim)
    }
}

impl Eager<[&Tensor; 1], (usize, usize)> for primitives::RepeatInterleave {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (repeats, dim): (usize, usize)) -> Result<Self::Output> {
        this.dim(dim)?;
        this.repeat_axis(repeats, dim, dim + 1)
    }
}

impl Eager<[&Tensor; 2], usize> for primitives::RepeatInterleaveCounts {
    type Output = Tensor;

    fn eager(self, [this, counts]: [&Tensor; 2], dim: usize) -> Result<Self::Output> {
        let n = this.dim(dim)?;
        this.check_indices(counts, "repeat_interleave")?;
        if counts.dims() != [n] {
            return Err(Error::ShapeMismatchBinary {
                lhs: vec![n],
                rhs: counts.dims().to_vec(),
            });
        }
        let data = counts.storage()?;
        let counts_layout = counts.layout()?;
        let lengths = || {
            counts_layout.strided_index().map(|i| {
                let value = coordinate(data, i)?;
                usize::try_from(value)
                    .map_err(|_| invalid("repeat counts must be nonnegative and representable"))
            })
        };
        let length = lengths().try_fold(0usize, |s, n| {
            s.checked_add(n?).ok_or(Error::ShapeElementCountOverflow)
        })?;
        let mut dims = this.dims().to_vec();
        dims[dim] = length;
        if crate::tensor::checked_element_count(&dims)? == 0 {
            return Tensor::zeros(dims, this.dtype(), this.device());
        }
        let ids = Tensor::from_exact_writer::<i64, _, _>(length, this.device(), |out| {
            for (index, count) in lengths().enumerate() {
                out.extend_repeated(
                    i64::try_from(index).map_err(|_| Error::ShapeElementCountOverflow)?,
                    count?,
                )?;
            }
            Ok(())
        })?;
        this.index_select(&ids, dim)
    }
}

impl Eager<[&Tensor; 1], (&[i32], &[isize])> for primitives::RollDims {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (shifts, dims): (&[i32], &[isize]),
    ) -> Result<Self::Output> {
        if shifts.len() != dims.len() {
            return Err(invalid("roll requires matching shift and axis counts"));
        }
        let axes = this.normalize_axes(dims)?;
        if this.elem_count() == 0 || axes.is_empty() {
            return Ok(this.clone());
        }
        if axes.len() == 1 {
            return this.roll(shifts[0], axes[0]);
        }
        // Each axis wraps exactly once per cycle. Advance the next outer
        // axis only after returning to the starting coordinate.
        let mut origin = vec![0; this.rank()];
        for (&shift, axis) in shifts.iter().zip(axes) {
            let size = this.dims()[axis];
            let amount = shift.unsigned_abs() as usize % size;
            origin[axis] = if shift > 0 && amount > 0 {
                size - amount
            } else {
                amount
            };
        }
        if origin.iter().all(|&v| v == 0) {
            return Ok(this.clone());
        }
        let mut position = origin.clone();
        let mut base = this.layout()?.start_offset()
            + origin
                .iter()
                .zip(this.stride()?)
                .map(|(&i, &s)| i * s)
                .sum::<usize>();
        let offsets = (0..this.elem_count()).map(|_| {
            let value = base;
            for axis in (0..this.rank()).rev() {
                let step = this.stride()?[axis];
                if position[axis] == this.dims()[axis] - 1 {
                    base -= position[axis] * step;
                    position[axis] = 0;
                } else {
                    base += step;
                    position[axis] += 1;
                }
                if position[axis] != origin[axis] {
                    break;
                }
            }
            Ok(value)
        });
        select(this, offsets, this.shape().clone())
    }
}

impl Eager<[&Tensor; 2], &[TensorIndex]> for primitives::SliceAssign {
    type Output = Tensor;

    fn eager(self, [this, source]: [&Tensor; 2], indices: &[TensorIndex]) -> Result<Self::Output> {
        this.check_update(source)?;
        let (target, reverse) = Layout::contiguous(this.shape())
            .as_ref()
            .slice_plan(indices)?;
        let source = source.broadcast_as(target.shape())?;
        if target.as_ref().checked_elem_count()? == 0 {
            return this.force_contiguous();
        }
        let strides = source.stride()?;
        let reverse = reverse
            .into_iter()
            .filter(|&dim| strides[dim] != 0 && source.dims()[dim] > 1)
            .collect::<Vec<_>>();
        let source = if reverse.is_empty() {
            source
        } else {
            source.flip(&reverse)?
        };
        this.updated(target.as_ref().strided_index().map(Ok), &source, false)
    }
}

impl<T: TensorElement> Eager<[&Tensor; 1], (&[TensorIndex], T)> for primitives::SliceFill {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (indices, value): (&[TensorIndex], T),
    ) -> Result<Self::Output> {
        this.slice_assign(indices, &Tensor::full(value, (), this.device())?)
    }
}

impl Eager<[&Tensor; 2], usize> for primitives::Take {
    type Output = Tensor;

    fn eager(self, [this, indexes]: [&Tensor; 2], dim: usize) -> Result<Self::Output> {
        this.dim(dim)?;
        this.check_indices(indexes, "take")?;
        let mut shape = this.dims()[..dim].to_vec();
        shape.extend_from_slice(indexes.dims());
        shape.extend_from_slice(&this.dims()[dim + 1..]);
        this.index_select(&indexes.flatten_all()?, dim)?.view(shape)
    }
}

impl Eager<[&Tensor; 3], usize> for primitives::SelectAssign {
    type Output = Tensor;

    fn eager(self, [this, indexes, source]: [&Tensor; 3], dim: usize) -> Result<Self::Output> {
        this.dim(dim)?;
        this.check_update(source)?;
        this.check_indices(indexes, "select_assign")?;
        if indexes.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: indexes.rank(),
            });
        }
        let mut shape = this.dims().to_vec();
        shape[dim] = indexes.elem_count();
        let source = source.broadcast_as(&shape[..])?;
        let plan = Selection::new(
            Layout::contiguous(this.shape()).as_ref(),
            &[(dim, indexes)],
            indexes.shape(),
            dim,
        )?;
        this.updated(plan.offsets("select_assign", false), &source, false)
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::GatherNd {
    type Output = Tensor;

    fn eager(self, [this, indexes]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        let (batch, columns) = this.nd_columns(indexes, "gather_nd")?;
        let arrays = columns.iter().enumerate().collect::<Vec<_>>();
        let plan = Selection::new(this.layout()?, &arrays, &batch, 0)?;
        select(
            this,
            plan.offsets("gather_nd", false),
            plan.base.shape().clone(),
        )
    }
}

impl Eager<[&Tensor; 3], bool> for primitives::ScatterNd {
    type Output = Tensor;

    fn eager(self, [this, indexes, source]: [&Tensor; 3], add: bool) -> Result<Self::Output> {
        this.check_update(source)?;
        let (batch, columns) = this.nd_columns(indexes, "scatter_nd")?;
        let arrays = columns.iter().enumerate().collect::<Vec<_>>();
        let plan = Selection::new(
            Layout::contiguous(this.shape()).as_ref(),
            &arrays,
            &batch,
            0,
        )?;
        let source = source.broadcast_as(plan.base.shape())?;
        this.updated(plan.offsets("scatter_nd", false), &source, add)
    }
}

impl Eager<(&Tensor, &[AdvancedIndex<'_>]), ()> for primitives::AdvancedIndex {
    type Output = Tensor;

    fn eager(
        self,
        (this, indices): (&Tensor, &[AdvancedIndex<'_>]),
        (): (),
    ) -> Result<Self::Output> {
        use AdvancedIndex::{Basic, Tensor as Array};
        use TensorIndex::{Ellipsis, Index, NewAxis, Slice};
        if let [Array(mask)] = indices
            && mask.dtype() == DType::U8
        {
            return this.mask_select(mask);
        }
        // First resolve basic slicing. Each array temporarily retains its
        // source axis, which is then consumed by the coordinate plan.
        let basic = indices
            .iter()
            .map(|i| match i {
                Basic(key) => *key,
                Array(_) => Slice {
                    start: None,
                    stop: None,
                    step: 1,
                },
            })
            .collect::<Vec<_>>();
        if !indices.iter().any(|i| matches!(i, Array(_))) {
            return this.slice(&basic);
        }
        let (layout, reverse) = this.layout()?.slice_plan(&basic)?;
        let consumed = basic
            .iter()
            .filter(|i| matches!(i, Index(_) | Slice { .. }))
            .count();
        let mut array_axes = Vec::new();
        let mut axis = 0;
        let mut free = 0;
        let mut insert = None;
        let mut gap = false;
        let mut batch = Shape::from(());
        for key in indices {
            // Scalar integer indexes join the advanced group when an array
            // occurs anywhere in the key, just as in NumPy.
            if matches!(key, Array(_) | Basic(Index(_))) {
                if gap {
                    insert = Some(0);
                }
                insert.get_or_insert(free);
            } else if insert.is_some() {
                gap = true;
            }
            match key {
                Basic(Index(_)) => {}
                Basic(NewAxis | Slice { .. }) => {
                    axis += 1;
                    free += 1;
                }
                Basic(Ellipsis) => {
                    axis += this.rank() - consumed;
                    free += this.rank() - consumed;
                }
                Array(tensor) => {
                    if tensor.dtype() == DType::U8 {
                        return Err(invalid("a uint8 mask must be the only index"));
                    }
                    this.check_indices(tensor, "advanced_index")?;
                    batch = batch.broadcast_shape_binary_op(tensor.shape())?;
                    array_axes.push((axis, *tensor));
                    axis += 1;
                }
            }
        }
        let insert = insert.expect("one or more tensor coordinates");
        let plan = Selection::new(layout.as_ref(), &array_axes, &batch, insert)?;
        let result = select(
            this,
            plan.offsets("advanced_index", true),
            plan.base.shape().clone(),
        )?;
        if reverse.is_empty() {
            return Ok(result);
        }
        // Reverse only selected pixels, after removing the indexed axes.
        let axes = reverse
            .into_iter()
            .map(|dim| {
                let free_dim = dim - array_axes.partition_point(|&(axis, _)| axis < dim);
                if free_dim >= insert {
                    free_dim + batch.rank()
                } else {
                    free_dim
                }
            })
            .collect::<Vec<_>>();
        result.flip(&axes)
    }
}
