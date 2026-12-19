use super::*;
use rivet_kernels::indexing::*;

fn checked(op: &'static str, value: i64, size: usize, signed: bool) -> Result<usize> {
    let index = if signed && value < 0 {
        size.checked_sub(value.unsigned_abs() as usize)
            .ok_or(Error::InvalidSlice {
                reason: "tensor index out of range",
            })?
    } else {
        usize::try_from(value).map_err(|_| Error::NegativeIndex { op, value })?
    };
    if index >= size {
        return Err(Error::InvalidIndex { op, index, size });
    }
    Ok(index)
}

pub(super) fn apply<E: Element>(id: OpId, p: &P, x: &[Input<'_>], out: &mut [E]) -> Result<()> {
    use OpId::*;
    let a = x[0].slice::<E>()?;
    let dims = x[0].dims();
    let op = id.name();
    match (id, p) {
        (SliceFill, P::SliceFill { indices, .. }) | (SliceAssign, P::Slice(indices)) => {
            out.copy_from_slice(a);
            let (target, rev) = crate::Layout::contiguous(&x[0].spec.shape)
                .as_ref()
                .slice_plan(indices)?;
            let offsets = target.as_ref();
            if let P::SliceFill { value, .. } = p {
                let v = scalar::<E>(*value)?;
                for j in offsets.strided_index() {
                    out[j] = v
                }
            } else {
                let data = x[1].slice::<E>()?;
                let map = x[1].map(target.dims())?;
                for (i, j) in offsets.strided_index().enumerate() {
                    out[j] = data[map.offset(reverse_offset(i, target.dims(), &rev))]
                }
            }
        }
        (GatherNd | ScatterNd, _) => {
            let (&depth, prefix) = x[1].dims().split_last().ok_or_else(|| invalid(id))?;
            let idx = x[1].integers()?;
            let inner = crate::tensor::checked_element_count(&dims[depth..])?;
            let mut shape = prefix.to_vec();
            shape.extend_from_slice(&dims[depth..]);
            let n = crate::tensor::checked_element_count(&shape)?;
            let offsets = (0..n).map(|i| {
                let mut base = 0;
                for d in 0..depth {
                    base =
                        base * dims[d] + checked(op, idx[i / inner * depth + d], dims[d], false)?;
                }
                Ok::<usize, Error>(base * inner + i % inner)
            });
            if id == GatherNd {
                for (v, j) in out.iter_mut().zip(offsets) {
                    *v = a[j?]
                }
            } else {
                out.copy_from_slice(a);
                update(
                    out,
                    x[2].slice()?,
                    &x[2].map(&shape)?,
                    offsets,
                    matches!(p, P::ScatterNd { add: true }),
                )?;
            }
        }
        (
            AdvancedIndex,
            P::Advanced {
                indices,
                array_positions,
            },
        ) => {
            use crate::TensorIndex::{Ellipsis, Index, Slice};
            let mut basic = indices.clone();
            let mut batch = crate::Shape::from(());
            for (&i, v) in array_positions.iter().zip(&x[1..]) {
                basic.insert(
                    i,
                    Slice {
                        start: None,
                        stop: None,
                        step: 1,
                    },
                );
                batch = batch.broadcast_shape_binary_op(&v.spec.shape)?;
            }
            let (layout, reverse) = crate::Layout::contiguous(&x[0].spec.shape)
                .as_ref()
                .slice_plan(&basic)?;
            let consumed = basic
                .iter()
                .filter(|k| matches!(k, Index(_) | Slice { .. }))
                .count();
            let (mut free, mut gap, mut insert) = (0, false, None);
            let mut columns = Vec::new();
            for (i, key) in basic.iter().enumerate() {
                let array = array_positions.contains(&i);
                if array || matches!(key, Index(_)) {
                    if gap {
                        insert = Some(0)
                    }
                    insert.get_or_insert(free);
                    if array {
                        let src = &x[columns.len() + 1];
                        columns.push((
                            free + columns.len(),
                            src.integers()?,
                            src.map(batch.dims())?,
                        ))
                    }
                } else {
                    gap |= insert.is_some();
                    free += if matches!(key, Ellipsis) {
                        dims.len() - consumed
                    } else {
                        1
                    }
                }
            }
            let insert = insert.unwrap_or(0);
            let mut result = layout.dims().to_vec();
            for (d, ..) in columns.iter().rev() {
                result.remove(*d);
            }
            result.splice(insert..insert, batch.dims().iter().copied());
            let inner: usize = result[insert + batch.rank()..].iter().product();
            for (i, v) in out.iter_mut().enumerate() {
                let mut index = i;
                let b = i / inner % batch.checked_elem_count()?;
                let mut base = layout.as_ref().start_offset();
                let mut d = result.len();
                for j in (0..layout.dims().len()).rev() {
                    let n = layout.dims()[j];
                    let pos = if let Some((_, arr, map)) = columns.iter().find(|c| c.0 == j) {
                        checked(op, arr[map.offset(b)], n, true)?
                    } else {
                        if d == insert + batch.rank() {
                            index /= batch.checked_elem_count()?;
                            d = insert
                        }
                        d -= 1;
                        let t = index % n;
                        index /= n;
                        if reverse.contains(&j) { n - t - 1 } else { t }
                    };
                    base += pos * layout.as_ref().stride()[j]
                }
                *v = a[base]
            }
        }
        _ => {
            let axis = match p {
                P::Dim(d) => crate::tensor::resolve_axis(*d, dims.len())?,
                P::None if id == Embedding => 0,
                _ => return Err(invalid(id)),
            };
            let width = dims[axis];
            let inner: usize = dims[axis + 1..].iter().product();
            let idx = x[1].integers()?;
            if id == RepeatInterleaveCounts {
                let mut target = out.iter_mut();
                if inner != 0 && width != 0 {
                    for block in a.chunks_exact(width * inner) {
                        for (&count, row) in idx.iter().zip(block.chunks_exact(inner)) {
                            let count =
                                usize::try_from(count).map_err(|_| Error::InvalidArgument {
                                    op,
                                    reason: "repeat counts must be nonnegative and representable",
                                })?;
                            for _ in 0..count {
                                for &v in row {
                                    *target.next().ok_or_else(|| invalid(id))? = v
                                }
                            }
                        }
                    }
                }
                if target.len() != 0 {
                    return Err(invalid(id));
                }
                return Ok(());
            }
            let name = if matches!(id, Take | Embedding) {
                "index_select"
            } else {
                op
            };
            let indices = idx
                .iter()
                .copied()
                .map(|j| checked(name, j, width, false))
                .collect::<Result<Vec<_>>>()?;
            match id {
                IndexSelect | Take | Embedding => take(a, width, inner, &indices, out),
                Gather => {
                    for (i, y) in out.iter_mut().enumerate() {
                        *y = a[gather_offset(i, dims, x[1].dims(), axis, indices[i])]
                    }
                }
                Scatter | ScatterAdd => {
                    out.copy_from_slice(a);
                    let offsets = indices.iter().enumerate().map(|(i, &j)| {
                        Ok::<usize, Error>(gather_offset(i, dims, x[1].dims(), axis, j))
                    });
                    update(
                        out,
                        x[2].slice()?,
                        &x[2].map(x[1].dims())?,
                        offsets,
                        id == ScatterAdd,
                    )?;
                }
                SelectAssign | IndexAdd => {
                    out.copy_from_slice(a);
                    let mut shape = dims.to_vec();
                    shape[axis] = indices.len();
                    let offsets = (0..crate::tensor::checked_element_count(&shape)?).map(|i| {
                        Ok::<usize, Error>(
                            (i / inner / indices.len() * width
                                + indices[i / inner % indices.len()])
                                * inner
                                + i % inner,
                        )
                    });
                    update(
                        out,
                        x[2].slice()?,
                        &x[2].map(&shape)?,
                        offsets,
                        id == IndexAdd,
                    )?;
                }
                _ => return Err(invalid(id)),
            }
        }
    }
    Ok(())
}
