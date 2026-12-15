//! Static shape transforms. Coordinate maps are built from axis sizes and
//! constant indices only. Their transpose is the existing additive index IR.
use super::{Expr, IndexAction, Primitive, invalid};
use crate::tensor::axis::resolve;
use crate::{Device, Error, Layout, PadMode, PaddingSide, Result, Shape, Tensor, TensorIndex};

pub(super) fn axes(dims: &[isize], rank: usize) -> Result<Vec<usize>> {
    let mut seen = vec![false; rank];
    dims.iter()
        .map(|&d| {
            let i = resolve(d, rank)?;
            if std::mem::replace(&mut seen[i], true) {
                return Err(Error::DuplicateAxis { dim: i });
            }
            Ok(i)
        })
        .collect()
}

pub(super) fn ids(n: usize) -> Result<Tensor> {
    Tensor::arange(
        0i64,
        i64::try_from(n).map_err(|_| Error::ShapeElementCountOverflow)?,
        &Device::Cpu,
    )
}

impl Expr {
    pub(super) fn dims(&self) -> &[usize] {
        self.spec.shape.dims()
    }
    pub(super) fn dim(&self, dim: usize) -> Result<usize> {
        self.dims().get(dim).copied().ok_or(Error::InvalidDim {
            dim,
            rank: self.dims().len(),
        })
    }
    pub fn view(&self, shape: impl Into<Shape>) -> Result<Self> {
        self.reshape(shape)
    }
    pub fn view_infer(&self, dims: &[i128]) -> Result<Self> {
        self.reshape_infer(dims)
    }
    pub fn expand(&self, shape: impl Into<Shape>) -> Result<Self> {
        self.broadcast_as(shape)
    }
    pub fn broadcast_left(&self, prefix: impl Into<Shape>) -> Result<Self> {
        let mut dims = prefix.into().into_dims();
        dims.extend(self.dims());
        self.broadcast_as(dims)
    }
    pub fn flatten(&self, start: usize, end: usize) -> Result<Self> {
        if self.dims().is_empty() {
            return self.reshape(1);
        }
        self.dim(start)?;
        self.dim(end)?;
        let mut dims = self.dims().to_vec();
        if start < end {
            let size = crate::shape::checked_element_count(&dims[start..=end])?;
            dims.splice(start..=end, [size]);
        }
        self.reshape(dims)
    }
    pub fn flatten_all(&self) -> Result<Self> {
        self.reshape(self.spec.shape.elem_count())
    }
    pub fn flatten_from(&self, start: usize) -> Result<Self> {
        self.flatten(start, self.dims().len().saturating_sub(1))
    }
    pub fn flatten_to(&self, end: usize) -> Result<Self> {
        self.flatten(0, end)
    }
    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        self.reshape(Layout::contiguous(&self.spec.shape).squeeze(dim)?.shape())
    }
    pub fn squeeze_all(&self) -> Result<Self> {
        self.reshape(
            self.dims()
                .iter()
                .copied()
                .filter(|&n| n != 1)
                .collect::<Vec<_>>(),
        )
    }
    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        self.reshape(Layout::contiguous(&self.spec.shape).unsqueeze(dim)?.shape())
    }
    pub fn squeeze_dims(&self, dims: &[isize]) -> Result<Self> {
        let mut a = axes(dims, self.dims().len())?;
        a.sort_unstable();
        let mut out = self.dims().to_vec();
        for i in a.into_iter().rev() {
            if out[i] == 1 {
                out.remove(i);
            }
        }
        self.reshape(out)
    }
    pub fn unsqueeze_dims(&self, dims: &[isize]) -> Result<Self> {
        let mut a = axes(dims, self.dims().len() + dims.len())?;
        a.sort_unstable();
        let mut out = self.dims().to_vec();
        for i in a {
            out.insert(i, 1)
        }
        self.reshape(out)
    }
    pub fn swap_dims(&self, a: usize, b: usize) -> Result<Self> {
        self.dim(a)?;
        self.dim(b)?;
        let mut order = (0..self.dims().len()).collect::<Vec<_>>();
        order.swap(a, b);
        self.permute(&order)
    }
    pub fn movedim(&self, source: isize, destination: isize) -> Result<Self> {
        self.movedims(&[source], &[destination])
    }
    pub fn movedims(&self, source: &[isize], destination: &[isize]) -> Result<Self> {
        if source.len() != destination.len() {
            return Err(invalid("movedim requires matching axis counts"));
        }
        let rank = self.dims().len();
        let src = axes(source, rank)?;
        let dst = axes(destination, rank)?;
        let mut out = vec![None; rank];
        for (&i, j) in src.iter().zip(dst) {
            out[j] = Some(i)
        }
        let mut rest = (0..rank).filter(|i| !src.contains(i));
        self.permute(
            &out.into_iter()
                .map(|v| v.or_else(|| rest.next()).expect("validated axes"))
                .collect::<Vec<_>>(),
        )
    }
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        Layout::contiguous(&self.spec.shape).narrow(dim, start, len)?;
        let start = i64::try_from(start).map_err(|_| Error::ShapeElementCountOverflow)?;
        self.index_select(&ids(len)?.add_scalar(start)?, dim)
    }
    pub fn get(&self, i: usize) -> Result<Self> {
        self.get_on_dim(0, i)
    }
    pub fn get_on_dim(&self, dim: usize, i: usize) -> Result<Self> {
        self.narrow(dim, i, 1)?.squeeze(dim)
    }
    pub fn iter_dim(&self, dim: usize) -> Result<Vec<Self>> {
        self.split(1, dim)
    }
    pub fn split(&self, size: usize, dim: usize) -> Result<Vec<Self>> {
        if size == 0 {
            return Err(invalid("split size must be positive"));
        }
        let n = self.dim(dim)?;
        (0..n)
            .step_by(size)
            .map(|s| self.narrow(dim, s, size.min(n - s)))
            .collect()
    }
    pub fn split_with_sizes(&self, sizes: &[usize], dim: usize) -> Result<Vec<Self>> {
        if sizes.iter().try_fold(0usize, |n, &v| n.checked_add(v)) != Some(self.dim(dim)?) {
            return Err(invalid("split sizes must cover the axis"));
        }
        let mut start = 0;
        sizes
            .iter()
            .map(|&len| {
                let value = self.narrow(dim, start, len)?;
                start += len;
                Ok(value)
            })
            .collect()
    }
    pub fn chunk(&self, chunks: usize, dim: usize) -> Result<Vec<Self>> {
        if chunks == 0 {
            return Err(Error::InvalidChunkCount { chunks });
        }
        let n = self.dim(dim)?;
        let sizes = (0..n.min(chunks))
            .map(|i| n / chunks + usize::from(i < n % chunks))
            .collect::<Vec<_>>();
        self.split_with_sizes(&sizes, dim)
    }
    pub fn flip(&self, dims: &[usize]) -> Result<Self> {
        let mut seen = vec![false; self.dims().len()];
        dims.iter().try_fold(self.clone(), |x, &dim| {
            let n = self.dim(dim)?;
            if std::mem::replace(&mut seen[dim], true) {
                return Err(Error::DuplicateAxis { dim });
            }
            x.index_select(&ids(n)?.flip(&[0])?, dim)
        })
    }
    pub fn roll(&self, shift: i32, dim: usize) -> Result<Self> {
        self.index_select(&ids(self.dim(dim)?)?.roll(shift, 0)?, dim)
    }
    pub fn roll_dims(&self, shifts: &[i32], dims: &[isize]) -> Result<Self> {
        if shifts.len() != dims.len() {
            return Err(invalid("roll requires matching shifts and axes"));
        }
        shifts
            .iter()
            .zip(axes(dims, self.dims().len())?)
            .try_fold(self.clone(), |x, (&s, d)| x.roll(s, d))
    }
    pub fn repeat(&self, repeats: impl Into<Shape>) -> Result<Self> {
        let mut times = repeats.into().into_dims();
        let mut shape = vec![1; times.len().saturating_sub(self.dims().len())];
        shape.extend(self.dims());
        times.resize(shape.len(), 1);
        let input = shape.iter().flat_map(|&n| [1, n]).collect::<Vec<_>>();
        let tiled = times
            .iter()
            .zip(&shape)
            .flat_map(|(&r, &n)| [r, n])
            .collect::<Vec<_>>();
        for (n, r) in shape.iter_mut().zip(times) {
            *n = n.checked_mul(r).ok_or(Error::ShapeElementCountOverflow)?
        }
        self.reshape(input)?.broadcast_as(tiled)?.reshape(shape)
    }
    pub fn repeat_dim(&self, dim: usize, times: usize) -> Result<Self> {
        self.dim(dim)?;
        let mut r = vec![1; self.dims().len()];
        r[dim] = times;
        self.repeat(r)
    }
    pub fn repeat_interleave(&self, repeats: usize, dim: usize) -> Result<Self> {
        let n = self.dim(dim)?;
        let mut out = self.dims().to_vec();
        out[dim] = n
            .checked_mul(repeats)
            .ok_or(Error::ShapeElementCountOverflow)?;
        let mut shape = self.dims().to_vec();
        shape.insert(dim + 1, repeats);
        self.unsqueeze(dim + 1)?.broadcast_as(shape)?.reshape(out)
    }
    pub fn repeat_interleave_counts(&self, counts: &Tensor, dim: usize) -> Result<Self> {
        self.index_select(
            &ids(self.dim(dim)?)?.repeat_interleave_counts(counts, 0)?,
            dim,
        )
    }
    pub fn unfold(&self, dim: usize, size: usize, step: usize) -> Result<Self> {
        let indexes = ids(self.dim(dim)?)?.unfold(0, size, step)?;
        let mut shape = self.dims().to_vec();
        shape.splice(dim..=dim, indexes.dims().iter().copied());
        self.index_select(&indexes.flatten_all()?, dim)?
            .reshape(shape)?
            .movedim((dim + 1) as isize, -1)
    }
    pub(super) fn read_flat(&self, indexes: &Tensor) -> Result<Self> {
        self.flatten_all()?
            .index_select(&indexes.flatten_all()?, 0)?
            .reshape(indexes.shape())
    }
    pub fn slice(&self, key: &[TensorIndex]) -> Result<Self> {
        let (layout, reverse) = Layout::contiguous(&self.spec.shape).slice_plan(key)?;
        let map = Tensor::from_exact_writer(layout.shape(), &Device::Cpu, |writer| {
            for id in layout.strided_index() {
                writer.write_next(id as i64)?
            }
            Ok(())
        })?;
        let map = if reverse.is_empty() {
            map
        } else {
            map.flip(&reverse)?
        };
        self.read_flat(&map)
    }
    pub fn diagonal(&self, offset: isize, a: usize, b: usize) -> Result<Self> {
        let rows = self.dim(a)?;
        let cols = self.dim(b)?;
        let x = self.movedims(&[a as isize, b as isize], &[-2, -1])?;
        let mut shape = x.dims().to_vec();
        shape.truncate(shape.len() - 2);
        let n = rows
            .checked_mul(cols)
            .ok_or(Error::ShapeElementCountOverflow)?;
        let (i, j) = if offset < 0 {
            (offset.unsigned_abs(), 0)
        } else {
            (0, offset as usize)
        };
        let width = rows.saturating_sub(i).min(cols.saturating_sub(j));
        let indexes = (0..width)
            .map(|k| ((i + k) * cols + j + k) as i64)
            .collect::<Vec<_>>();
        let dim = shape.len();
        shape.push(n);
        x.reshape(shape)?
            .index_select(&Tensor::from_vec(indexes, width, &Device::Cpu)?, dim)
    }
    pub fn diag(&self, offset: isize) -> Result<Self> {
        if self.dims().len() == 2 {
            return self.diagonal(offset, 0, 1);
        }
        if self.dims().len() != 1 {
            return Err(invalid("diag expects a vector or matrix"));
        }
        let n = self.dim(0)?;
        let side = n
            .checked_add(offset.unsigned_abs())
            .ok_or(Error::ShapeElementCountOverflow)?;
        let len = side
            .checked_mul(side)
            .ok_or(Error::ShapeElementCountOverflow)?;
        let i = if offset < 0 {
            offset.unsigned_abs() * side
        } else {
            offset as usize
        };
        let map = Tensor::from_vec(
            (0..n).map(|j| (i + j * (side + 1)) as i64).collect(),
            n,
            &Device::Cpu,
        )?;
        let place = IndexAction::placement(&Shape::from(len), &map, 0)?;
        self.bind(Primitive::Index(place), &[self])?
            .reshape([side, side])
    }
    pub fn trace(&self, offset: isize, a: usize, b: usize) -> Result<Self> {
        let x = self.diagonal(offset, a, b)?;
        x.sum(&[x.dims().len() - 1], false)
    }
    pub fn cat(xs: &[&Self], dim: usize) -> Result<Self> {
        let first = *xs.first().ok_or(Error::EmptyTensorList)?;
        first.dim(dim)?;
        let mut shape = first.dims().to_vec();
        shape[dim] = 0;
        for x in xs {
            first.check_scan_peer(x)?;
            if x.dims().len() != shape.len()
                || x.dims()
                    .iter()
                    .enumerate()
                    .any(|(i, &v)| i != dim && v != shape[i])
            {
                return Err(invalid("cat requires matching non-concatenated dimensions"));
            }
            shape[dim] = shape[dim]
                .checked_add(x.dim(dim)?)
                .ok_or(Error::ShapeElementCountOverflow)?;
        }
        Shape::from(shape).checked_elem_count()?;
        // Pair adjacent inputs before placing them. This keeps the sum of
        // the intermediate widths per level linear in the output width.
        fn join(xs: &[&Expr], dim: usize) -> Result<Expr> {
            if let [x] = xs {
                return Ok((*x).clone());
            }
            let (a, b) = xs.split_at(xs.len() / 2);
            let left = join(a, dim)?;
            let right = join(b, dim)?;
            let mut shape = left.dims().to_vec();
            let offset = shape[dim];
            shape[dim] += right.dim(dim)?;
            let full = Shape::from(shape);
            let place = |x: &Expr, start: usize| {
                let index = ids(x.dim(dim)?)?.add_scalar(
                    i64::try_from(start).map_err(|_| Error::ShapeElementCountOverflow)?,
                )?;
                x.bind(
                    Primitive::Index(IndexAction::placement(&full, &index, dim)?),
                    &[x],
                )
            };
            place(&left, 0)?.add(&place(&right, offset)?)
        }
        join(xs, dim)
    }
    pub fn stack(xs: &[&Self], dim: usize) -> Result<Self> {
        let expanded = xs
            .iter()
            .map(|x| x.unsqueeze(dim))
            .collect::<Result<Vec<_>>>()?;
        Self::cat(&expanded.iter().collect::<Vec<_>>(), dim)
    }
    pub fn pad_constant(&self, widths: &[(usize, usize)], value: f64) -> Result<Self> {
        let rank = self.dims().len();
        if widths.len() > rank {
            return Err(invalid("too many padding axes"));
        }
        let mut out = self.clone();
        for (dim, &(l, r)) in (rank - widths.len()..rank).zip(widths) {
            if l == 0 && r == 0 {
                continue;
            }
            let fill = |n| {
                let mut dims = out.dims().to_vec();
                dims[dim] = n;
                self.scalar(value)?.broadcast_as(dims)
            };
            out = Self::cat(&[&fill(l)?, &out, &fill(r)?], dim)?;
        }
        Ok(out)
    }
    pub fn pad(&self, widths: &[(usize, usize)], mode: PadMode) -> Result<Self> {
        if matches!(mode, PadMode::Zero) {
            return self.pad_constant(widths, 0.);
        }
        let rank = self.dims().len();
        if widths.len() > rank {
            return Err(invalid("too many padding axes"));
        }
        let mut out = self.clone();
        for (dim, &w) in (rank - widths.len()..rank).zip(widths) {
            if w != (0, 0) {
                out = out.index_select(&ids(self.dim(dim)?)?.pad(&[w], mode)?, dim)?
            }
        }
        Ok(out)
    }
    fn pad_axis(&self, dim: usize, l: usize, r: usize, mode: PadMode) -> Result<Self> {
        self.dim(dim)?;
        let mut widths = vec![(0, 0); self.dims().len()];
        widths[dim] = (l, r);
        self.pad(&widths, mode)
    }
    pub fn pad_with_zeros(&self, dim: usize, left: usize, right: usize) -> Result<Self> {
        self.pad_axis(dim, left, right, PadMode::Zero)
    }
    pub fn pad_with_same(&self, dim: usize, left: usize, right: usize) -> Result<Self> {
        self.pad_axis(dim, left, right, PadMode::Edge)
    }
    pub fn stack_padded(xs: &[&Self], shape: &[usize], fill: f64) -> Result<Self> {
        let values = xs
            .iter()
            .map(|x| {
                if x.dims().len() != shape.len() {
                    return Err(invalid("sample rank mismatch"));
                }
                let widths = shape
                    .iter()
                    .zip(x.dims())
                    .map(|(&n, &m)| {
                        n.checked_sub(m)
                            .map(|r| (0, r))
                            .ok_or_else(|| invalid("sample exceeds padded shape"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                x.pad_constant(&widths, fill)
            })
            .collect::<Result<Vec<_>>>()?;
        Self::stack(&values.iter().collect::<Vec<_>>(), 0)
    }
    pub fn pad_sequence(xs: &[&Self], fill: f64, side: PaddingSide) -> Result<(Self, Self)> {
        let first = xs.first().ok_or(Error::EmptyTensorList)?;
        let lengths = xs.iter().map(|x| x.dim(0)).collect::<Result<Vec<_>>>()?;
        let max = lengths.iter().copied().max().unwrap_or(0);
        let values = xs
            .iter()
            .zip(&lengths)
            .map(|(x, &len)| {
                let (l, r) = match side {
                    PaddingSide::Left => (max - len, 0),
                    PaddingSide::Right => (0, max - len),
                };
                let mut widths = vec![(0, 0); x.dims().len()];
                widths[0] = (l, r);
                x.pad_constant(&widths, fill)
            })
            .collect::<Result<Vec<_>>>()?;
        let lens = Tensor::from_vec(
            lengths.into_iter().map(|n| n as i64).collect(),
            xs.len(),
            &first.spec.device,
        )?;
        Ok((
            Self::stack(&values.iter().collect::<Vec<_>>(), 0)?,
            first.constant(&lens)?,
        ))
    }
}

impl Expr {
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        if self.spec.device.same_device(device) {
            Ok(self.clone())
        } else {
            self.copy_to(device)
        }
    }
    pub fn copy_to(&self, device: &Device) -> Result<Self> {
        self.bind(Primitive::DeviceCopy(device.clone()), &[self])
    }
    pub fn copy_many_to(xs: &[&Self], device: &Device) -> Result<Vec<Self>> {
        xs.iter().map(|x| x.copy_to(device)).collect()
    }
}
