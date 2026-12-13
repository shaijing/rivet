use super::{Tensor, TensorIndex, axis::resolve};
use crate::cpu_backend::index::{coordinate, select, update};
use crate::{DType, Error, Layout, Result, Shape, Storage, WithDType};
use std::ops::Range;

/// Mix basic slice components with broadcastable integer tensor coordinates.
/// A broadcastable single U8 tensor uses [`Tensor::mask_select`]. In a
/// mixed key a mask consumes the matching consecutive source axes.
#[derive(Clone, Copy, Debug)]
pub enum AdvancedIndex<'a> {
    Basic(TensorIndex),
    Tensor(&'a Tensor),
}

/// Lazy length-one views along one dimension.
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
        let n = self.dim(dim)?;
        if size == 0 {
            return Err(invalid("split size must be positive"));
        }
        let mut parts = Vec::new();
        parts
            .try_reserve_exact(n.div_ceil(size))
            .map_err(|_| Error::ShapeElementCountOverflow)?;
        for start in (0..n).step_by(size) {
            parts.push(self.narrow(dim, start, size.min(n - start))?);
        }
        Ok(parts)
    }

    /// Split using exact lengths. Zero-length sections remain present.
    pub fn split_with_sizes(&self, sizes: &[usize], dim: usize) -> Result<Vec<Self>> {
        let n = self.dim(dim)?;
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
                let part = self.narrow(dim, offset, size)?;
                offset += size;
                Ok(part)
            })
            .collect()
    }

    pub fn swap_dims(&self, a: usize, b: usize) -> Result<Self> {
        self.transpose(a, b)
    }

    pub fn movedim(&self, source: isize, destination: isize) -> Result<Self> {
        self.movedims(&[source], &[destination])
    }

    /// Place selected axes at their final positions while preserving the
    /// relative order of every unselected axis.
    pub fn movedims(&self, source: &[isize], destination: &[isize]) -> Result<Self> {
        if source.len() != destination.len() {
            return Err(invalid("movedim requires matching axis counts"));
        }
        let source = self.normalize_axes(source)?;
        let destination = self.normalize_axes(destination)?;
        let mut order = vec![None; self.rank()];
        let mut moved = vec![false; self.rank()];
        for (src, dst) in source.into_iter().zip(destination) {
            order[dst] = Some(src);
            moved[src] = true;
        }
        let mut remaining = (0..self.rank()).filter(|&i| !moved[i]);
        let axes = order
            .into_iter()
            .map(|axis| {
                axis.or_else(|| remaining.next())
                    .expect("validated permutation")
            })
            .collect::<Vec<_>>();
        self.permute(&axes)
    }

    /// Remove selected singleton axes, ignoring nonsingleton axes.
    pub fn squeeze_dims(&self, dims: &[isize]) -> Result<Self> {
        let mut axes = self.normalize_axes(dims)?;
        axes.sort_unstable();
        axes.into_iter()
            .rev()
            .try_fold(self.untracked_alias(), |tensor, axis| tensor.squeeze(axis))
    }

    /// Insert singleton axes at positions relative to the final output rank.
    pub fn unsqueeze_dims(&self, dims: &[isize]) -> Result<Self> {
        let rank = self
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
            .try_fold(self.untracked_alias(), |tensor, axis| {
                tensor.unsqueeze(axis)
            })
    }

    pub fn iter_dim(&self, dim: usize) -> Result<TensorDimIter> {
        Ok(TensorDimIter {
            input: self.untracked_alias(),
            dim,
            range: 0..self.dim(dim)?,
        })
    }

    /// Tile complete slices along one axis.
    pub fn repeat_dim(&self, dim: usize, times: usize) -> Result<Self> {
        self.repeat_axis(times, dim, dim)
    }

    /// Repeat each element consecutively along one axis.
    pub fn repeat_interleave(&self, repeats: usize, dim: usize) -> Result<Self> {
        self.dim(dim)?;
        self.repeat_axis(repeats, dim, dim + 1)
    }

    // Insert the repetition axis before the source axis for tiles and
    // after it for interleaving. Keep it zero-strided until the final copy.
    fn repeat_axis(&self, repeats: usize, dim: usize, insert: usize) -> Result<Self> {
        let n = self.dim(dim)?;
        if repeats == 1 {
            return Ok(self.untracked_alias());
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
        check_untracked!("repeat_interleave_counts", counts);
        let n = self.dim(dim)?;
        self.check_indices(counts, "repeat_interleave")?;
        if counts.dims() != [n] {
            return Err(Error::ShapeMismatchBinary {
                lhs: vec![n],
                rhs: counts.dims().to_vec(),
            });
        }
        let host_counts = counts.cpu()?;
        let counts = &host_counts;
        let data = counts.storage().cpu()?.as_ref();
        let lengths = || {
            counts.strided_index().map(|i| {
                let value = coordinate(data, i)?;
                usize::try_from(value)
                    .map_err(|_| invalid("repeat counts must be nonnegative and representable"))
            })
        };
        let length = lengths().try_fold(0usize, |s, n| {
            s.checked_add(n?).ok_or(Error::ShapeElementCountOverflow)
        })?;
        let mut dims = self.dims().to_vec();
        dims[dim] = length;
        if crate::shape::checked_element_count(&dims)? == 0 {
            #[cfg(feature = "autograd")]
            if self.requires_grad() && crate::autograd::is_grad_enabled() {
                return self.narrow(dim, 0, 0)?.reshape(dims);
            }
            return Self::zeros(dims, self.dtype(), self.device());
        }
        let ids = Self::from_exact_writer::<i64, _, _>(length, self.device(), |out| {
            for (index, count) in lengths().enumerate() {
                out.extend_repeated(
                    i64::try_from(index).map_err(|_| Error::ShapeElementCountOverflow)?,
                    count?,
                )?;
            }
            Ok(())
        })?;
        self.index_select(&ids, dim)
    }

    /// Circular shifts on distinct signed axes, applied in input order.
    pub fn roll_dims(&self, shifts: &[i32], dims: &[isize]) -> Result<Self> {
        if shifts.len() != dims.len() {
            return Err(invalid("roll requires matching shift and axis counts"));
        }
        let axes = self.normalize_axes(dims)?;
        if self.elem_count() == 0 || axes.is_empty() {
            return Ok(self.untracked_alias());
        }
        if axes.len() == 1 {
            return self.roll(shifts[0], axes[0]);
        }
        if self.device().is_cuda() {
            return shifts
                .iter()
                .zip(axes)
                .try_fold(self.clone(), |x, (&shift, dim)| x.roll(shift, dim));
        }
        #[cfg(feature = "autograd")]
        if self.requires_grad() && crate::autograd::is_grad_enabled() {
            return shifts
                .iter()
                .zip(axes)
                .try_fold(self.clone(), |t, (&shift, axis)| t.roll(shift, axis));
        }
        // Each axis wraps exactly once per cycle. Advance the next outer
        // axis only after returning to the starting coordinate.
        let mut origin = vec![0; self.rank()];
        for (&shift, axis) in shifts.iter().zip(axes) {
            let size = self.dims()[axis];
            let amount = shift.unsigned_abs() as usize % size;
            origin[axis] = if shift > 0 && amount > 0 {
                size - amount
            } else {
                amount
            };
        }
        if origin.iter().all(|&v| v == 0) {
            return Ok(self.untracked_alias());
        }
        let mut position = origin.clone();
        let mut base = self.layout().start_offset()
            + origin
                .iter()
                .zip(self.stride())
                .map(|(&i, &s)| i * s)
                .sum::<usize>();
        let offsets = (0..self.elem_count()).map(|_| {
            let value = base;
            for axis in (0..self.rank()).rev() {
                let step = self.stride()[axis];
                if position[axis] == self.dims()[axis] - 1 {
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
        let storage = select(self.storage().cpu()?, offsets)?;
        Self::from_exact_owned_storage(Storage::Cpu(storage), self.shape().clone())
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
        self.check_update(source)?;
        let (target, reverse) = Layout::contiguous(self.shape()).slice_plan(indices)?;
        let source = source.broadcast_as(target.shape())?;
        let reverse = reverse
            .into_iter()
            .filter(|&dim| {
                #[cfg(feature = "autograd")]
                if source.requires_grad() && crate::autograd::is_grad_enabled() {
                    // A zero-stride leaf may still have distinct logical gradients.
                    return source.dims()[dim] > 1;
                }
                source.stride()[dim] != 0 && source.dims()[dim] > 1
            })
            .collect::<Vec<_>>();
        let source = if reverse.is_empty() {
            source
        } else {
            source.flip(&reverse)?
        };
        if self.device().is_cuda() {
            let positions = Self::from_exact_try_iter(
                target
                    .strided_index()
                    .map(|p| i64::try_from(p).map_err(|_| Error::ShapeElementCountOverflow)),
                target.checked_elem_count()?,
                self.device(),
            )?;
            return self
                .flatten_all()?
                .scatter(&positions, &source.flatten_all()?, 0)?
                .reshape(self.shape());
        }
        let output = self.updated(target.strided_index().map(Ok), &source, false)?;
        #[cfg(feature = "autograd")]
        let output = output.record_advanced_slice(self, &source, target)?;
        Ok(output)
    }

    /// Fill a basic slice without modifying the original allocation.
    pub fn slice_fill<T: WithDType>(&self, indices: &[TensorIndex], value: T) -> Result<Self> {
        self.slice_assign(indices, &Self::full(value, (), self.device())?)
    }

    fn updated(
        &self,
        offsets: impl Iterator<Item = Result<usize>>,
        source: &Self,
        add: bool,
    ) -> Result<Self> {
        let storage = update(
            self.storage().cpu()?,
            self.layout(),
            offsets,
            source.storage().cpu()?,
            source.layout(),
            add,
        )?;
        Self::from_exact_owned_storage(Storage::Cpu(storage), self.shape().clone())
    }

    /// Replace one axis with all dimensions of a nonnegative integer index tensor.
    pub fn take(&self, indexes: &Self, dim: usize) -> Result<Self> {
        check_untracked!("take", indexes);
        self.dim(dim)?;
        self.check_indices(indexes, "take")?;
        let mut shape = self.dims()[..dim].to_vec();
        shape.extend_from_slice(indexes.dims());
        shape.extend_from_slice(&self.dims()[dim + 1..]);
        self.index_select(&indexes.flatten_all()?, dim)?.view(shape)
    }

    /// Assign whole slices selected by a vector. The last duplicate wins.
    pub fn select_assign(&self, indexes: &Self, source: &Self, dim: usize) -> Result<Self> {
        check_untracked!("select_assign", indexes);
        self.dim(dim)?;
        self.check_update(source)?;
        self.check_indices(indexes, "select_assign")?;
        if indexes.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: indexes.rank(),
            });
        }
        let mut shape = self.dims().to_vec();
        shape[dim] = indexes.elem_count();
        let source = source.broadcast_as(&shape[..])?;
        if self.device().is_cuda() {
            let mut lane = vec![1; self.rank()];
            lane[dim] = indexes.elem_count();
            let ids = indexes.reshape(lane)?.broadcast_as(source.shape())?;
            return self.scatter(&ids, &source, dim);
        }
        let plan = Selection::new(
            &Layout::contiguous(self.shape()),
            &[(dim, indexes)],
            indexes.shape(),
            dim,
        )?;
        self.update_selection(&plan, &source, false, "select_assign")
    }

    fn update_selection(
        &self,
        plan: &Selection<'_>,
        source: &Self,
        add: bool,
        op: &'static str,
    ) -> Result<Self> {
        let output = self.updated(plan.offsets(op, false), source, add)?;
        #[cfg(feature = "autograd")]
        if (self.requires_grad() || source.requires_grad()) && crate::autograd::is_grad_enabled() {
            return output.record_advanced_update(self, source, add, plan.offsets(op, false));
        }
        Ok(output)
    }
}

// Numeric index arrays broadcast across one shared block of output axes.
// The remaining axes retain their basic-view strides. Every cursor advances
// in the same row-major order, so offsets never need an output-sized buffer.
struct Column<'a> {
    data: crate::CpuStorageRef<'a>,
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
        layout: &Layout,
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
        let len = base.checked_elem_count()?;
        let mut columns = Vec::with_capacity(arrays.len());
        for &(axis, tensor) in arrays {
            let size = layout.dims()[axis];
            if len != 0 && size == 0 {
                return Err(invalid("cannot index an empty axis"));
            }
            let source = tensor.layout().broadcast_as(batch)?;
            let mut strides = vec![0; base.dims().len()];
            strides[insert..insert + batch.rank()].copy_from_slice(source.stride());
            columns.push(Column {
                data: tensor.storage().cpu()?.as_ref(),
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
            .map(|column| (column, column.layout.strided_index()))
            .collect::<Vec<_>>();
        self.base.strided_index().map(move |base| {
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

    // Coordinate metadata is validated on the host. Tensor values and
    // additive scatter updates stay on the CUDA device.
    fn cuda_coordinates(
        &self,
        axes: &[(usize, &Tensor)],
        batch: &Shape,
        insert: usize,
        signed: bool,
        op: &'static str,
    ) -> Result<(Self, Shape)> {
        let host = axes
            .iter()
            .map(|(axis, t)| Ok((*axis, t.cpu()?)))
            .collect::<Result<Vec<_>>>()?;
        let arrays = host.iter().map(|(i, t)| (*i, t)).collect::<Vec<_>>();
        let plan = Selection::new(&Layout::contiguous(self.shape()), &arrays, batch, insert)?;
        let shape = plan.base.shape().clone();
        let ids = Self::from_exact_try_iter(
            plan.offsets(op, signed)
                .map(|index| i64::try_from(index?).map_err(|_| Error::ShapeElementCountOverflow)),
            shape.checked_elem_count()?,
            self.device(),
        )?;
        Ok((ids, shape))
    }

    /// Select tuples of nonnegative leading-axis coordinates. For indexes
    /// shaped `[..., K]`, return `[..., input.dims()[K..]]`.
    pub fn gather_nd(&self, indexes: &Self) -> Result<Self> {
        check_untracked!("gather_nd", indexes);
        let (batch, columns) = self.nd_columns(indexes, "gather_nd")?;
        let arrays = columns.iter().enumerate().collect::<Vec<_>>();
        if self.device().is_cuda() {
            let (ids, shape) = self.cuda_coordinates(&arrays, &batch, 0, false, "gather_nd")?;
            return self.flatten_all()?.index_select(&ids, 0)?.reshape(shape);
        }
        let plan = Selection::new(self.layout(), &arrays, &batch, 0)?;
        let storage = select(self.storage().cpu()?, plan.offsets("gather_nd", false))?;
        let output =
            Self::from_exact_owned_storage(Storage::Cpu(storage), plan.base.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record_advanced_read(self, || {
            let logical = Selection::new(&Layout::contiguous(self.shape()), &arrays, &batch, 0)?;
            logical.offsets("gather_nd", false).collect()
        })?;
        Ok(output)
    }

    /// Update the regions read by `gather_nd`, broadcasting the source to
    /// that shape. Duplicate coordinates are processed in logical order.
    pub fn scatter_nd(&self, indexes: &Self, source: &Self, add: bool) -> Result<Self> {
        check_untracked!("scatter_nd", indexes);
        self.check_update(source)?;
        let (batch, columns) = self.nd_columns(indexes, "scatter_nd")?;
        let arrays = columns.iter().enumerate().collect::<Vec<_>>();
        if self.device().is_cuda() {
            let (ids, shape) = self.cuda_coordinates(&arrays, &batch, 0, false, "scatter_nd")?;
            let updates = source.broadcast_as(shape)?.flatten_all()?;
            let base = self.flatten_all()?;
            let output = if add {
                base.index_add(&ids, &updates, 0)?
            } else {
                base.scatter(&ids, &updates, 0)?
            };
            return output.reshape(self.shape());
        }
        let plan = Selection::new(&Layout::contiguous(self.shape()), &arrays, &batch, 0)?;
        let source = source.broadcast_as(plan.base.shape())?;
        self.update_selection(&plan, &source, add, "scatter_nd")
    }

    // A mixed mask becomes one array per consumed axis. Resolve ellipses
    // before validating the mask dimensions, independently of inserted axes.
    fn masked_index(&self, indices: &[AdvancedIndex<'_>]) -> Result<Self> {
        use AdvancedIndex::{Basic, Tensor as Array};
        use TensorIndex::{Ellipsis, Index, NewAxis, Slice};
        let consumed = indices
            .iter()
            .map(|key| match key {
                Basic(NewAxis | Ellipsis) => 0,
                Array(t) if t.dtype() == DType::U8 => t.rank(),
                _ => 1,
            })
            .sum::<usize>();
        let omitted = self
            .rank()
            .checked_sub(consumed)
            .ok_or(invalid("too many tensor indices"))?;
        let mut source = self.clone();
        let mut axis = 0;
        let mut masks = Vec::new();
        let mut ellipsis = false;
        for key in indices {
            match key {
                Basic(NewAxis) => {}
                Basic(Ellipsis) => {
                    if ellipsis {
                        return Err(Error::InvalidSlice {
                            reason: "only one ellipsis is allowed",
                        });
                    }
                    ellipsis = true;
                    axis += omitted;
                }
                Basic(Index(_) | Slice { .. }) => axis += 1,
                Array(t) if t.dtype() != DType::U8 => axis += 1,
                Array(mask) => {
                    if !source.device().same_device(mask.device()) {
                        return Err(Error::DeviceMismatch);
                    }
                    if mask.rank() == 0 {
                        source = source.unsqueeze(axis)?;
                        masks.push(mask.reshape([1])?.nonzero()?);
                        axis += 1;
                    } else {
                        if source.dims().get(axis..axis + mask.rank()) != Some(mask.dims()) {
                            return Err(invalid("boolean mask does not match the indexed axes"));
                        }
                        axis += mask.rank();
                        masks.push(mask.nonzero()?);
                    }
                }
            }
        }
        let mut masks = masks.iter();
        let mut expanded = Vec::with_capacity(indices.len());
        for key in indices {
            if let Array(mask) = key
                && mask.dtype() == DType::U8
            {
                expanded.extend(
                    masks
                        .next()
                        .expect("one coordinate group per mask")
                        .iter()
                        .map(Array),
                );
            } else {
                expanded.push(*key);
            }
        }
        source.advanced_index(&expanded)
    }

    /// Apply basic keys and integer tensor indexing. Integer arrays broadcast
    /// together. Consecutive advanced components insert the broadcast shape
    /// at their position. Separated components move it to the front.
    pub fn advanced_index(&self, indices: &[AdvancedIndex<'_>]) -> Result<Self> {
        check_untracked!("advanced_index", indices);
        use AdvancedIndex::{Basic, Tensor as Array};
        use TensorIndex::{Ellipsis, Index, NewAxis, Slice};
        if let [Array(mask)] = indices
            && mask.dtype() == DType::U8
            && self.shape().broadcast_shape_binary_op(mask.shape()).is_ok()
        {
            return self.mask_select(mask);
        }
        if indices
            .iter()
            .any(|key| matches!(key,Array(mask) if mask.dtype()==DType::U8))
        {
            return self.masked_index(indices);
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
            return self.slice(&basic);
        }
        let (layout, reverse) = self.layout().slice_plan(&basic)?;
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
                    axis += self.rank() - consumed;
                    free += self.rank() - consumed;
                }
                Array(tensor) => {
                    self.check_indices(tensor, "advanced_index")?;
                    batch = batch.broadcast_shape_binary_op(tensor.shape())?;
                    array_axes.push((axis, *tensor));
                    axis += 1;
                }
            }
        }
        let insert = insert.expect("one or more tensor coordinates");
        if self.device().is_cuda() {
            let view = self.slice(&basic)?;
            let (ids, shape) =
                view.cuda_coordinates(&array_axes, &batch, insert, true, "advanced_index")?;
            return view.flatten_all()?.index_select(&ids, 0)?.reshape(shape);
        }
        let plan = Selection::new(&layout, &array_axes, &batch, insert)?;
        let storage = select(self.storage().cpu()?, plan.offsets("advanced_index", true))?;
        let result =
            Self::from_exact_owned_storage(Storage::Cpu(storage), plan.base.shape().clone())?;
        #[cfg(feature = "autograd")]
        let result = result.record_advanced_read(self, || {
            let (layout, _) = Layout::contiguous(self.shape()).slice_plan(&basic)?;
            let logical = Selection::new(&layout, &array_axes, &batch, insert)?;
            logical.offsets("advanced_index", true).collect()
        })?;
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
