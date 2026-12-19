use super::*;

pub(crate) fn view(c: &Context) -> Result<Vec<InferredTensor>> {
    let x = c.x();
    let p = c.p;
    let mut d = x.dims().to_vec();
    let r = d.len();
    let layout = || Layout::contiguous(&x.shape);
    match c.id {
        View | Reshape | ViewInfer | ReshapeInfer => {
            let n = x.shape.checked_elem_count()?;
            let s = if matches!(c.id, ViewInfer | ReshapeInfer) {
                Shape::infer(c.shape()?, n)?
            } else {
                Shape::from(c.sizes()?)
            };
            if s.checked_elem_count()? != n {
                return Err(Error::InvalidReshape {
                    from: d,
                    to: s.into_dims(),
                });
            }
            return c.like(s.dims());
        }
        BroadcastAs => return c.like(layout().as_ref().broadcast_as(c.sizes()?)?.dims()),
        BroadcastLeft => {
            let mut left = c.sizes()?;
            left.extend(d);
            d = left;
        }
        T => {
            c.require(r >= 2, "expected a matrix")?;
            d.swap(r - 1, r - 2);
        }
        SwapDims | Transpose => {
            let [a, b] = *c.dims()? else {
                return Err(c.err("expected two axes"));
            };
            d.swap(resolve(a, r)?, resolve(b, r)?);
        }
        MoveDim | MoveDims => {
            let src = axes(&p.source, r)?;
            let dst = axes(&p.destination, r)?;
            c.require(
                src.len() == dst.len() && (c.id == MoveDims || src.len() == 1),
                "invalid axis mapping",
            )?;
            let mut out: Vec<_> = d
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (!src.contains(&i)).then_some(v))
                .collect();
            let mut moves: Vec<_> = dst.into_iter().zip(src).collect();
            moves.sort_unstable();
            for (i, j) in moves {
                out.insert(i, d[j]);
            }
            d = out;
        }
        Permute => return c.like(layout().as_ref().permute(&axes(c.dims()?, r)?)?.dims()),
        SqueezeAll => d.retain(|&n| n != 1),
        Squeeze | SqueezeDims => {
            let mut a = if c.id == Squeeze {
                vec![c.axis()?]
            } else {
                axes(c.dims()?, r)?
            };
            a.sort_unstable();
            for i in a.into_iter().rev() {
                if d[i] == 1 {
                    d.remove(i);
                }
            }
        }
        Unsqueeze => d.insert(resolve(c.dim()?, r + 1)?, 1),
        UnsqueezeDims => {
            let mut a = axes(c.dims()?, add(r, c.dims()?.len())?)?;
            a.sort_unstable();
            for i in a {
                d.insert(i, 1);
            }
        }
        FlattenAll => d = vec![x.shape.checked_elem_count()?],
        Flatten | FlattenFrom | FlattenTo => {
            if r == 0 {
                return c.like(&[1]);
            }
            let (a, b) = match c.id {
                FlattenFrom => (c.axis()?, r - 1),
                FlattenTo => (0, c.axis()?),
                _ => {
                    let [a, b] = *c.dims()? else {
                        return Err(c.err("expected two axes"));
                    };
                    (resolve(a, r)?, resolve(b, r)?)
                }
            };
            if a < b {
                let size = Shape::from(&d[a..=b]).checked_elem_count()?;
                d.splice(a..=b, [size]);
            }
        }
        Unfold => {
            return c.like(
                layout()
                    .as_ref()
                    .unfold(c.axis()?, c.size()?, p.step.unwrap_or(1))?
                    .dims(),
            );
        }
        Narrow => {
            return c.like(
                layout()
                    .as_ref()
                    .narrow(c.axis()?, p.start, c.size()?)?
                    .dims(),
            );
        }
        Get if r == 0 => (),
        Get | GetOnDim => {
            let i = if c.id == Get { 0 } else { c.axis()? };
            layout().as_ref().narrow(i, p.start, 1)?;
            d.remove(i);
        }
        Slice => return c.like(layout().as_ref().slice_plan(&p.indices)?.0.dims()),
        IterDim => d[c.axis()?] = 1,
        Chunk | Split | SplitWithSizes => {
            let i = c.axis()?;
            let n = d[i];
            if c.id == SplitWithSizes {
                c.require(
                    p.size.iter().copied().try_fold(0, add)? == n,
                    "invalid split sizes",
                )?;
                return Ok(p
                    .size
                    .iter()
                    .map(|&size| {
                        d[i] = size;
                        c.tensor(&d, x.dtype)
                    })
                    .collect());
            }
            let s = c.size()?;
            c.require(s > 0, "expected positive size")?;
            let count = if c.id == Chunk {
                n.min(s)
            } else {
                n.div_ceil(s)
            };
            let mut results = Vec::new();
            results
                .try_reserve_exact(count)
                .map_err(|_| Error::ShapeElementCountOverflow)?;
            for j in 0..count {
                d[i] = if c.id == Chunk {
                    n / count + usize::from(j < n % count)
                } else {
                    s.min(n - j * s)
                };
                results.push(c.tensor(&d, x.dtype));
            }
            return Ok(results);
        }
        Repeat => {
            if r < p.size.len() {
                d.splice(0..0, vec![1; p.size.len() - r]);
            }
            for (v, &n) in d.iter_mut().zip(&p.size) {
                *v = mul(*v, n)?;
            }
        }
        RepeatDim | RepeatInterleave => {
            let i = c.axis()?;
            d[i] = mul(d[i], c.size()?)?;
        }
        RepeatInterleaveCounts => {
            let i = c.axis()?;
            same_shape(&[d[i]], c.xs[1].dims())?;
            c.require(c.xs[1].dtype.is_int(), "expected integer counts")?;
            let mut t = c.tensor(&d, x.dtype);
            t.shape[i] = (d[i] == 0).then_some(0);
            return Ok(vec![t]);
        }
        Pad | PadConstant | PadWithZeros | PadWithSame => {
            let start = if matches!(c.id, Pad | PadConstant) {
                r.checked_sub(p.padding.len())
                    .ok_or(c.err("too many padding pairs"))?
            } else {
                c.require(p.padding.len() == 1, "expected a padding pair")?;
                c.axis()?
            };
            for (i, &(l, h)) in p.padding.iter().enumerate() {
                d[start + i] = add(add(d[start + i], l)?, h)?;
            }
        }
        _ => return Err(c.err("unexpected view rule")),
    }
    c.like(&d)
}

/// Borrow input metadata so stacking a batch does not clone each sample's shape.
pub(in crate::tensor::ops) fn join_plan<'a>(
    id: OpId,
    dim: isize,
    mut inputs: impl ExactSizeIterator<Item = (&'a [usize], DType, &'a Device)>,
) -> Result<(Shape, usize)> {
    let count = inputs.len();
    let (first, dtype, device) = inputs.next().ok_or(Error::EmptyTensorList)?;
    let stack = id == Stack;
    let axis = resolve(dim, first.len() + usize::from(stack))?;
    let mut dims = Vec::with_capacity(first.len() + usize::from(stack));
    dims.extend_from_slice(first);
    for (other, t, dev) in inputs {
        if dev != device {
            return Err(Error::DeviceMismatch);
        }
        same_dtype(dtype, t)?;
        if stack {
            same_shape(first, other)?;
        } else {
            if first.len() != other.len()
                || first[..axis] != other[..axis]
                || first[axis + 1..] != other[axis + 1..]
            {
                return Err(Error::ShapeMismatchBinary {
                    lhs: first.to_vec(),
                    rhs: other.to_vec(),
                });
            }
            dims[axis] = add(dims[axis], other[axis])?;
        }
    }
    if stack {
        dims.insert(axis, count);
    }
    let shape = Shape::from(dims);
    shape.checked_elem_count()?;
    Ok((shape, axis))
}

pub(crate) fn join(c: &Context) -> Result<Vec<InferredTensor>> {
    if matches!(c.id, Cat | Stack) {
        let (shape, _) = join_plan(
            c.id,
            c.dim()?,
            c.xs.iter().map(|x| (x.dims(), x.dtype, &x.device)),
        )?;
        return c.like(shape.dims());
    }
    if c.id == CopyManyTo {
        return Ok(c.xs.iter().map(|x| c.tensor(x.dims(), x.dtype)).collect());
    }
    c.uniform()?;
    let mut d = c.x().dims().to_vec();
    let count = c.xs.len();
    match c.id {
        Meshgrid | CartesianGrid => {
            d.clear();
            for x in c.xs {
                c.require(x.shape.rank() == 1, "expected vectors")?;
                d.push(x.dims()[0]);
            }
            if c.p.xy && count > 1 {
                d.swap(0, 1);
            }
            if c.id == Meshgrid {
                return Ok(vec![c.tensor(&d, c.x().dtype); count]);
            }
            d.push(count);
        }
        StackPadded => {
            d = c.sizes()?;
            for x in c.xs {
                c.require(
                    x.shape.rank() == d.len() && x.dims().iter().zip(&d).all(|(a, b)| a <= b),
                    "shape mismatch: invalid sample shape",
                )?;
            }
            d.insert(0, count);
        }
        PadSequence => {
            c.require(!d.is_empty(), "expected sequences")?;
            for x in c.xs {
                c.require(
                    x.dims().get(1..) == Some(&d[1..]),
                    "incompatible sequence dimensions",
                )?;
                d[0] = d[0].max(x.dims()[0]);
            }
            d.insert(0, count);
            return Ok(vec![
                c.tensor(&d, c.x().dtype),
                c.tensor(&[count], DType::I64),
            ]);
        }
        _ => return Err(c.err("unexpected join rule")),
    }
    c.like(&d)
}

pub(crate) fn indexing(c: &Context) -> Result<Vec<InferredTensor>> {
    let mut d = c.x().dims().to_vec();
    if c.id == AdvancedIndex {
        if c.xs.len() == 2 && c.xs[1].dtype == DType::U8 && c.p.indices.is_empty() {
            c.require(
                c.p.array_positions.is_empty() || c.p.array_positions == [0],
                "invalid mask position",
            )?;
            let s = c.broadcast()?;
            return Ok(vec![
                c.dynamic(vec![s.dims().contains(&0).then_some(0)], c.x().dtype),
            ]);
        }
        c.require(
            c.xs[1..].iter().all(|v| v.dtype != DType::U8),
            "a uint8 mask must be the only index",
        )?;
        return advanced(c);
    }
    let idx = &c.xs[1];
    let s = idx.dims();
    c.require(idx.dtype.is_int(), "expected integer indices")?;
    match c.id {
        DynamicSlice | BatchDynamicSlice => {
            let sizes = c.dims()?;
            let offset = usize::from(c.id == BatchDynamicSlice);
            c.require(
                matches!(idx.dtype, DType::I32 | DType::I64),
                "starts must be int32 or int64",
            )?;
            c.require(
                !sizes.is_empty() && sizes.len() + offset <= d.len(),
                "invalid window rank",
            )?;
            c.require(
                if offset == 1 {
                    s == [d[0], sizes.len()]
                } else {
                    s == [sizes.len()]
                },
                "invalid starts shape",
            )?;
            for (dim, &size) in d[offset..].iter_mut().zip(sizes) {
                c.require(
                    size >= 0 && size as usize <= *dim,
                    "window exceeds input dimension",
                )?;
                *dim = size as usize;
            }
        }
        IndexSelect | Embedding | Take => {
            let i = if c.id == Embedding {
                c.require(d.len() == 2, "expected embedding matrix")?;
                0
            } else {
                c.axis()?
            };
            c.require(c.id == Take || s.len() == 1, "expected index vector")?;
            d.splice(i..=i, s.iter().copied());
        }
        Gather => {
            let i = c.axis()?;
            c.require(
                d.len() == s.len() && s.iter().enumerate().all(|(j, &v)| j == i || v <= d[j]),
                "invalid gather shape",
            )?;
            return c.like(s);
        }
        GatherNd | ScatterNd => {
            let (&k, b) = s.split_last().ok_or(c.err("expected index tuples"))?;
            c.require(k <= d.len(), "too many coordinates")?;
            let mut result = b.to_vec();
            result.extend_from_slice(&d[k..]);
            if c.id == GatherNd {
                return c.like(&result);
            }
            same_dtype(c.x().dtype, c.xs[2].dtype)?;
            Layout::contiguous(&c.xs[2].shape)
                .as_ref()
                .broadcast_as(result)?;
        }
        Scatter | ScatterAdd | IndexAdd | SelectAssign => {
            let axis = c.axis()?;
            let source = &c.xs[2];
            same_dtype(c.x().dtype, source.dtype)?;
            if matches!(c.id, IndexAdd | SelectAssign) {
                c.require(s.len() == 1, "expected index vector")?;
                let mut expected = d.clone();
                expected[axis] = s[0];
                if c.id == SelectAssign {
                    Layout::contiguous(&source.shape)
                        .as_ref()
                        .broadcast_as(expected)?;
                } else {
                    same_shape(&expected, source.dims())?;
                }
            } else {
                same_shape(s, source.dims())?;
                c.require(
                    s.len() == d.len()
                        && s.iter().enumerate().all(|(i, &v)| i == axis || v == d[i]),
                    "invalid scatter shape",
                )?;
            }
        }
        _ => return Err(c.err("unexpected indexing rule")),
    }
    c.like(&d)
}

fn advanced(c: &Context) -> Result<Vec<InferredTensor>> {
    use crate::TensorIndex::*;
    let mut indices = c.p.indices.clone();
    let mut positions = c.p.array_positions.clone();
    if positions.is_empty() {
        positions = (0..c.xs.len() - 1).collect();
    }
    c.require(
        positions.len() == c.xs.len() - 1 && positions.windows(2).all(|a| a[0] < a[1]),
        "invalid array positions",
    )?;
    let mut batch = Shape::from(());
    for (&i, x) in positions.iter().zip(&c.xs[1..]) {
        c.require(
            i <= indices.len() && x.dtype.is_int(),
            "invalid array index",
        )?;
        indices.insert(
            i,
            Slice {
                start: None,
                stop: None,
                step: 1,
            },
        );
        batch = batch.broadcast_shape_binary_op(&x.shape)?;
    }
    let mut d = Layout::contiguous(&c.x().shape)
        .as_ref()
        .slice_plan(&indices)?
        .0
        .dims()
        .to_vec();
    if positions.is_empty() {
        return c.like(&d);
    }
    let consumed = indices
        .iter()
        .filter(|i| matches!(i, Slice { .. } | Index(_)))
        .count();
    let mut free = 0;
    let mut insert = None;
    let mut gap = false;
    for (j, key) in indices.iter().enumerate() {
        let array = positions.binary_search(&j).is_ok();
        if array || matches!(key, Index(_)) {
            if gap {
                insert = Some(0);
            }
            insert.get_or_insert(free);
            if array {
                d.remove(free);
            }
        } else {
            gap |= insert.is_some();
            free += if matches!(key, Ellipsis) {
                c.x().shape.rank() - consumed
            } else {
                1
            };
        }
    }
    let pos = insert.unwrap_or(0);
    d.splice(pos..pos, batch.into_dims());
    c.like(&d)
}
