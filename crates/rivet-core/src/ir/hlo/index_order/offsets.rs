use crate::ir::hlo::index_order::*;

impl Lower<'_> {
    fn offset_add(&mut self, base: Value, pos: Value, stride: i64) -> Value {
        let ty = base.get_type(self.ctx);
        let step = self.splat(ty, stride as u64);
        let term = emit!(self, MultiplyOp, pos, step, ty);
        emit!(self, AddOp, base, term, ty)
    }

    fn repeat_positions(&mut self, counts: Value, n: i64, m: i64) -> Result<Value> {
        let ty = counts.get_type(self.ctx);
        let zero = self.splat(ty, 0);
        let negative = self.cmp(counts, zero, I64, Dir::Lt)?;
        self.check(negative, &[n], RuntimeCheck::InvalidIndex)?;
        let sum = self.reduce(counts, &[n], I64, &[0], Sum)?;
        let expected = self.splat(sum.get_type(self.ctx), m as u64);
        let mismatch = self.cmp(sum, expected, I64, Dir::Ne)?;
        self.check(mismatch, &[], RuntimeCheck::DynamicShape)?;
        let out = tensor(self.ctx, &[m], element(I64));
        let mut ids = self.splat(out, 0);
        if n > 1 && m > 0 {
            // Every run boundary advances the source index. Coincident
            // boundaries account for zero counts, including leading zeros.
            let ends = self.prefix_sum(counts, n);
            let ends = self.axis_slice(ends, I64, 0, 0, n - 1);
            let one = self.splat(ends.get_type(self.ctx), 1);
            ids = self.flat_scatter(ids, ends, one, I64, Sum)?;
            ids = self.prefix_sum(ids, m);
        }
        Ok(ids)
    }

    fn update_offsets(
        &mut self,
        base: Value,
        offsets: Value,
        data: Value,
        (len, count): (i64, i64),
        d: DType,
        add: bool,
    ) -> Result<Value> {
        if count == 0 || len == 0 {
            return Ok(base);
        }
        let output = base.get_type(self.ctx);
        let ty = tensor(self.ctx, &[len], element(d));
        let base = emit!(self, ReshapeOp, base, ty);
        let it = tensor(self.ctx, &[count], element(I64));
        let offsets = emit!(self, ReshapeOp, offsets, it);
        let dt = tensor(self.ctx, &[count], element(d));
        let data = emit!(self, ReshapeOp, data, dt);
        let updated = if add {
            self.flat_scatter(base, offsets, data, d, Sum)?
        } else {
            // StableHLO scatter has no update ordering. Reduce positions by
            // max, then gather the last logical update for each destination.
            let pt = tensor(self.ctx, &[len], element(I64));
            let init = self.splat(pt, u64::MAX);
            let pos = emit!(self, IotaOp, it, 0);
            let last = self.flat_scatter(init, offsets, pos, I64, Max)?;
            let touched = self.cmp(last, init, I64, Dir::Ne)?;
            let chosen = self.flat_gather(data, count, last, &[len], d);
            emit!(self, SelectOp, touched, chosen, base, ty)
        };
        Ok(emit!(self, ReshapeOp, updated, output))
    }
}

impl LoweringCall<'_, '_> {
    pub(super) fn indexing(&mut self) -> Result<Value> {
        let s = self.step;
        let id = s.op;
        let shape = |i: usize| self.shapes[s.inputs[i]].as_slice();
        let a = shape(0);
        let len = a.iter().product();
        let out = &self.shapes[s.results.start];
        let d = self.specs[s.inputs[0]].dtype;
        let x = self.args[0];
        let b = &mut *self.b;
        if id == DynamicSlice {
            let ty = self.types[s.results.start];
            if out.contains(&0) {
                return Ok(b.splat(ty, 0));
            }
            let starts = self.args[1];
            let index_dtype = self.specs[s.inputs[1]].dtype;
            let rank = shape(1).len() - 1;
            if rank > 0 {
                let r = rank as i64;
                let dims = GatherDimensionNumbersAttr {
                    offset_dims: (r..out.len() as i64).collect(),
                    collapsed_slice_dims: vec![],
                    operand_batching_dims: (0..r).collect(),
                    start_indices_batching_dims: (0..r).collect(),
                    start_index_map: (r..r + shape(1)[rank]).collect(),
                    index_vector_dim: r,
                };
                let mut window = out.clone();
                window[..rank].fill(1);
                return Ok(emit!(b, GatherOp, x, starts, ty, dims, window));
            }
            let scalar = tensor(b.ctx, &[], element(index_dtype));
            let mut offsets = Vec::with_capacity(a.len());
            for axis in 0..a.len() as i64 {
                offsets.push(if axis < shape(1)[0] {
                    let v = b.axis_slice(starts, index_dtype, 0, axis, 1);
                    emit!(b, ReshapeOp, v, scalar)
                } else {
                    b.splat(scalar, 0)
                });
            }
            return Ok(emit!(b, DynamicSliceOp, x, offsets, ty, out.clone()));
        }
        // No coordinate is read when another axis makes the result empty.
        if out.contains(&0) && matches!(id, IndexSelect | Take | Embedding | Gather | GatherNd) {
            return Ok(b.splat(self.types[s.results.start], 0));
        }
        let (target, offsets) = match &s.params {
            OpParams::Slice(indices) | OpParams::SliceFill { indices, .. } => {
                let (layout, reverse) = crate::Layout::contiguous(&self.specs[s.inputs[0]].shape)
                    .as_ref()
                    .slice_plan(indices)?;
                let target: Vec<_> = layout.dims().iter().map(|&v| v as i64).collect();
                let ty = tensor(b.ctx, &target, element(I64));
                let mut offsets = b.splat(ty, layout.start_offset() as u64);
                for (i, &stride) in layout.stride().iter().enumerate() {
                    let pos = emit!(b, IotaOp, ty, i);
                    offsets = b.offset_add(offsets, pos, stride as i64);
                }
                if !reverse.is_empty() {
                    offsets = emit!(b, ReverseOp, offsets, ty, reverse)
                }
                (target, offsets)
            }
            OpParams::Advanced {
                indices,
                array_positions,
            } => {
                if s.inputs.len() == 2 && self.specs[s.inputs[1]].dtype == DType::U8 {
                    let broadcast = self.specs[s.inputs[0]]
                        .shape
                        .broadcast_shape_binary_op(&self.specs[s.inputs[1]].shape)?;
                    let dims = broadcast
                        .dims()
                        .iter()
                        .map(|&v| v as i64)
                        .collect::<Vec<_>>();
                    let data = b.broadcast(x, a, &dims, d)?;
                    let mask = b.broadcast(self.args[1], shape(1), &dims, DType::U8)?;
                    return b.compact_mask(data, mask, &dims, d, out[0]);
                }
                use crate::TensorIndex::{Ellipsis, Index, Slice};
                let mut basic = indices.clone();
                let mut positions = array_positions.clone();
                if positions.is_empty() {
                    positions = (0..self.args.len() - 1).collect()
                }
                for &i in &positions {
                    basic.insert(
                        i,
                        Slice {
                            start: None,
                            stop: None,
                            step: 1,
                        },
                    )
                }
                let (layout, reverse) = crate::Layout::contiguous(&self.specs[s.inputs[0]].shape)
                    .as_ref()
                    .slice_plan(&basic)?;
                let consumed = basic
                    .iter()
                    .filter(|v| matches!(v, Index(_) | Slice { .. }))
                    .count();
                let (mut free, mut gap, mut insert) = (0, false, None);
                let mut columns = Vec::new();
                for (i, key) in basic.iter().enumerate() {
                    let array = positions.contains(&i);
                    if array || matches!(key, Index(_)) {
                        if gap {
                            insert = Some(0)
                        }
                        insert.get_or_insert(free);
                        if array {
                            columns.push(free + columns.len())
                        }
                    } else {
                        gap |= insert.is_some();
                        free += if matches!(key, Ellipsis) {
                            a.len() - consumed
                        } else {
                            1
                        };
                    }
                }
                let start = insert.unwrap_or(0);
                let batch = out.len() + columns.len() - layout.dims().len();
                let ty = tensor(b.ctx, out, element(I64));
                let mut offsets = b.splat(ty, layout.start_offset() as u64);
                let mut next = 0;
                for (i, &stride) in layout.stride().iter().enumerate() {
                    let width = layout.dims()[i] as i64;
                    let pos = if let Some(col) = columns.iter().position(|&axis| axis == i) {
                        let src = shape(col + 1);
                        let idx = b.i64_value(self.args[col + 1], src);
                        let idx = b.check_index(idx, src, width, true)?;
                        let end = start + batch;
                        emit!(
                            b,
                            BroadcastInDimOp,
                            idx,
                            ty,
                            (end - src.len()..end).collect()
                        )
                    } else {
                        let axis = if next >= start { next + batch } else { next };
                        next += 1;
                        let pos = emit!(b, IotaOp, ty, axis);
                        if reverse.contains(&i) {
                            let top = b.splat(ty, (width - 1) as u64);
                            emit!(b, SubtractOp, top, pos, ty)
                        } else {
                            pos
                        }
                    };
                    offsets = b.offset_add(offsets, pos, stride as i64);
                }
                return Ok(b.flat_gather(x, len, offsets, out, d));
            }
            _ if matches!(id, GatherNd | ScatterNd) => {
                let (&k, prefix) = shape(1)
                    .split_last()
                    .ok_or_else(|| invalid("missing coordinates"))?;
                let k = k as usize;
                let target = [prefix, &a[k..]].concat();
                let ty = tensor(b.ctx, &target, element(I64));
                let mut offsets = b.splat(ty, 0);
                let indices = b.i64_value(self.args[1], shape(1));
                let it = tensor(b.ctx, prefix, element(I64));
                // Scan histories append a whole row. Keep the same index
                // validation but avoid an index tensor per output element.
                if shape(1) == [1]
                    && a[0] > 0
                    && matches!(s.params, OpParams::ScatterNd { add: false })
                {
                    let idx = emit!(b, ReshapeOp, indices, it);
                    let idx = b.check_index(idx, &[], a[0], false)?;
                    let mut starts = vec![b.splat(it, 0); a.len()];
                    starts[0] = idx;
                    let mut row = a.to_vec();
                    row[0] = 1;
                    let row = tensor(b.ctx, &row, element(d));
                    let update = emit!(b, ReshapeOp, self.args[2], row);
                    let output = self.types[s.results.start];
                    return Ok(emit!(b, DynamicUpdateSliceOp, x, update, starts, output));
                }
                for (i, &width) in a.iter().enumerate() {
                    let pos = if i < k {
                        let slice = b.axis_slice(indices, I64, prefix.len(), i as i64, 1);
                        let idx = emit!(b, ReshapeOp, slice, it);
                        let idx = b.check_index(idx, prefix, width, false)?;
                        emit!(b, BroadcastInDimOp, idx, ty, (0..prefix.len()).collect())
                    } else {
                        emit!(b, IotaOp, ty, i - k + prefix.len())
                    };
                    offsets = b.offset_add(offsets, pos, a[i + 1..].iter().product());
                }
                (target, offsets)
            }
            _ => {
                let axis = match s.params {
                    OpParams::Dim(dim) => crate::tensor::resolve_axis(dim, a.len())?,
                    OpParams::None if id == Embedding => 0,
                    _ => return Err(invalid("missing index axis")),
                };
                let indices = b.i64_value(self.args[1], shape(1));
                let per_element = matches!(id, Gather | Scatter | ScatterAdd);
                let (indices, target) = if id == RepeatInterleaveCounts {
                    (
                        b.repeat_positions(indices, a[axis], out[axis])?,
                        out.clone(),
                    )
                } else {
                    let target = if per_element {
                        shape(1).to_vec()
                    } else {
                        [&a[..axis], shape(1), &a[axis + 1..]].concat()
                    };
                    (b.check_index(indices, shape(1), a[axis], false)?, target)
                };
                let ty = tensor(b.ctx, &target, element(I64));
                let mut offsets = b.splat(ty, 0);
                for i in 0..a.len() {
                    let pos = if i == axis {
                        if per_element {
                            indices
                        } else {
                            emit!(
                                b,
                                BroadcastInDimOp,
                                indices,
                                ty,
                                (axis..axis + shape(1).len()).collect()
                            )
                        }
                    } else {
                        let axis = if i < axis || per_element {
                            i
                        } else {
                            i + shape(1).len() - 1
                        };
                        emit!(b, IotaOp, ty, axis)
                    };
                    offsets = b.offset_add(offsets, pos, a[i + 1..].iter().product());
                }
                (target, offsets)
            }
        };
        let data = match s.params {
            OpParams::SliceFill { value, .. } => {
                if value.dtype() != d {
                    return Err(Error::UnexpectedDType {
                        expected: d,
                        actual: value.dtype(),
                    });
                }
                let ty = tensor(b.ctx, &target, element(d));
                if let Some(&scalar) = self.args.get(1) {
                    emit!(b, BroadcastInDimOp, scalar, ty, vec![])
                } else {
                    b.splat(ty, scalar_bits(value))
                }
            }
            OpParams::Slice(_) => b.broadcast(self.args[1], shape(1), &target, d)?,
            _ if self.args.len() == 3 => b.broadcast(self.args[2], shape(2), &target, d)?,
            _ => return Ok(b.flat_gather(x, len, offsets, &target, d)),
        };
        let add = matches!(id, ScatterAdd | IndexAdd)
            || matches!(s.params, OpParams::ScatterNd { add: true });
        b.update_offsets(x, offsets, data, (len, target.iter().product()), d, add)
    }
}
