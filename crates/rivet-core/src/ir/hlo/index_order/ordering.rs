use crate::ir::hlo::index_order::*;

impl Lower<'_> {
    // XLA can flush subnormal floating operands to zero. Signed integer
    // keys preserve their order, merge signed zeros and place all NaNs last.
    pub(in crate::ir::hlo) fn order_key(
        &mut self,
        x: Value,
        shape: &[i64],
        d: DType,
        descending: bool,
    ) -> Result<(Value, DType)> {
        let (kind, inf) = match d {
            DType::F16 => (DType::I16, 0x7c00),
            DType::BF16 => (DType::I16, 0x7f80),
            DType::F32 => (DType::I32, 0x7f800000),
            DType::F64 => (I64, 0x7ff0000000000000),
            _ => return Ok((x, d)),
        };
        let ty = tensor(self.ctx, shape, element(kind));
        let raw = emit!(self, BitcastConvertOp, x, ty);
        let zero = self.splat(ty, 0);
        let max = (1u64 << (d.size_in_bytes() * 8 - 1)) - 1;
        let mask = self.splat(ty, max);
        let magnitude = emit!(self, AndOp, raw, mask, ty);
        let neg = self.cmp(raw, zero, kind, Dir::Lt)?;
        let minus = emit!(self, SubtractOp, zero, magnitude, ty);
        let value = emit!(self, SelectOp, neg, minus, magnitude, ty);
        let inf = self.splat(ty, inf);
        let nan = self.cmp(magnitude, inf, kind, Dir::Gt)?;
        let end = if descending {
            self.splat(ty, max + 1)
        } else {
            mask
        };
        Ok((emit!(self, SelectOp, nan, end, value, ty), kind))
    }

    pub(in crate::ir::hlo) fn stable_sort(
        &mut self,
        x: Value,
        shape: &[i64],
        d: DType,
        axis: usize,
        descending: bool,
    ) -> Result<(Value, Value)> {
        let ty = tensor(self.ctx, shape, element(I64));
        let indices = emit!(self, IotaOp, ty, axis);
        self.sort_pair((x, d), (indices, I64), axis, descending)
    }

    pub(in crate::ir::hlo) fn sort_pair(
        &mut self,
        (x, d): (Value, DType),
        (y, e): (Value, DType),
        axis: usize,
        descending: bool,
    ) -> Result<(Value, Value)> {
        let types = vec![x.get_type(self.ctx), y.get_type(self.ctx)];
        let op = SortOp::new(self.ctx, vec![x, y], types, axis as u64, true);
        let key = tensor(self.ctx, &[], element(d));
        let value = tensor(self.ctx, &[], element(e));
        let block = BasicBlock::new(self.ctx, None, vec![key, key, value, value]);
        block.insert_at_back(op.comparator_region(self.ctx), self.ctx);
        let a = block.deref(self.ctx).get_argument(0);
        let b = block.deref(self.ctx).get_argument(1);
        let mut inner = Lower {
            ctx: self.ctx,
            block,
            status: None,
        };
        let (a, key_type) = inner.order_key(a, &[], d, descending)?;
        let (b, _) = inner.order_key(b, &[], d, descending)?;
        let before = inner.cmp(a, b, key_type, if descending { Dir::Gt } else { Dir::Lt })?;
        ReturnOp::new(self.ctx, before)
            .get_operation()
            .insert_at_back(block, self.ctx);
        let ptr = op.get_operation();
        ptr.insert_at_back(self.block, self.ctx);
        Ok((
            ptr.deref(self.ctx).get_result(0),
            ptr.deref(self.ctx).get_result(1),
        ))
    }
}
impl LoweringCall<'_, '_> {
    pub(super) fn ordering(&mut self) -> Result<(Value, Option<Value>)> {
        let b = &mut *self.b;
        let s = self.step;
        let input = s.inputs[0];
        let shape = &self.shapes[input];
        let d = self.specs[input].dtype;
        let out = self.types[s.results.start];
        let pair = s.results.len() == 2;
        let other = || self.types[s.results.start + 1];
        if self.shapes[s.results.start].contains(&0) {
            return Ok((b.splat(out, 0), pair.then(|| b.splat(other(), 0))));
        }
        let (dim, descending) = match s.params {
            OpParams::Descending(v) => (-1, v),
            OpParams::Sort { dim, descending }
            | OpParams::TopK {
                dim,
                largest: descending,
                ..
            } => (dim, descending),
            OpParams::DimKeep { dim, .. }
            | OpParams::Quantile { dim, .. }
            | OpParams::Percentile { dim, .. } => (dim, false),
            _ => return Err(invalid("expected ordering parameters")),
        };
        let axis = crate::tensor::resolve_axis(dim, shape.len())?;
        let n = shape[axis];
        let x = self.args[0];
        let (mut values, mut ids) = b.stable_sort(x, shape, d, axis, descending)?;
        match s.params {
            OpParams::TopK { k, sorted, .. } => {
                values = b.axis_slice(values, d, axis, 0, k as i64);
                ids = b.axis_slice(ids, I64, axis, 0, k as i64);
                if !sorted {
                    (ids, values) = b.sort_pair((ids, I64), (values, d), axis, false)?;
                }
            }
            OpParams::DimKeep { .. } => {
                let mid = (n - 1) / 2;
                let sorted = values;
                values = b.axis_slice(values, d, axis, mid, 1);
                ids = b.axis_slice(ids, I64, axis, mid, 1);
                if d.is_float() {
                    let last = b.axis_slice(sorted, d, axis, n - 1, 1);
                    let any = b.cmp(last, last, d, Dir::Ne)?;
                    // Median propagates the first NaN and its source position.
                    let nan = b.cmp(x, x, d, Dir::Ne)?;
                    let ty = tensor(b.ctx, shape, element(I64));
                    let pos = emit!(b, IotaOp, ty, axis);
                    let end = b.splat(ty, n as u64);
                    let candidate = emit!(b, SelectOp, nan, pos, end, ty);
                    let first = b.reduce(candidate, shape, I64, &[axis], Min)?;
                    let it = ids.get_type(b.ctx);
                    let first = emit!(b, ReshapeOp, first, it);
                    ids = emit!(b, SelectOp, any, first, ids, it);
                    values = emit!(b, SelectOp, any, last, values, values.get_type(b.ctx));
                }
                values = emit!(b, ReshapeOp, values, out);
                if pair {
                    ids = emit!(b, ReshapeOp, ids, other());
                }
            }
            OpParams::Quantile { q, .. } | OpParams::Percentile { p: q, .. } => {
                let rank = (if s.op == Percentile { q / 100. } else { q }) * ((n - 1) as f64);
                let lo = (rank as i64).min(n - 1);
                let f = rank.fract();
                let mut dims = shape.clone();
                dims[axis] = 1;
                let a = b.axis_slice(values, d, axis, lo, 1);
                let a = b.wide(a, &dims);
                let ty = a.get_type(b.ctx);
                let mut r = a;
                if f != 0. && lo < n - 1 {
                    let hi = b.axis_slice(values, d, axis, lo + 1, 1);
                    let hi = b.wide(hi, &dims);
                    let u = b.number(ty, DType::F64, 1. - f);
                    let v = b.number(ty, DType::F64, f);
                    let left = emit!(b, MultiplyOp, a, u, ty);
                    let right = emit!(b, MultiplyOp, hi, v, ty);
                    let sum = emit!(b, AddOp, left, right, ty);
                    let same = b.cmp(a, hi, DType::F64, Dir::Eq)?;
                    r = emit!(b, SelectOp, same, a, sum, ty);
                }
                if d.is_float() {
                    let last = b.axis_slice(values, d, axis, n - 1, 1);
                    let last = b.wide(last, &dims);
                    let nan = b.cmp(last, last, DType::F64, Dir::Ne)?;
                    r = emit!(b, SelectOp, nan, last, r, ty);
                }
                values = emit!(b, ReshapeOp, r, out);
            }
            _ => {}
        }
        Ok(if matches!(s.op, Argsort | ArgTopK | ArgsortLastDim) {
            (ids, None)
        } else {
            (values, pair.then_some(ids))
        })
    }
}
