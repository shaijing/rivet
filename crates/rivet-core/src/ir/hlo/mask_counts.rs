//! Dense masks, compaction and category counts. Dynamic result sizes come
//! from the same specialization as the rest of the frozen graph.

use rivet_pjrt::RuntimeCheck;

use crate::DType::{F64, I64, U8};
use crate::OpId::*;
use crate::ir::hlo::*;

impl LoweringCall<'_, '_> {
    pub(crate) fn mask_counts(self) -> Result<()> {
        let s = self.step;
        let b = &mut *self.b;
        let i = s.inputs[0];
        let x = self.args[0];
        let shape = &self.shapes[i];
        let d = self.specs[i].dtype;
        let dst = s.results.start;
        let out = &self.shapes[dst];
        let ty = self.types[dst];
        let n = shape.iter().product::<i64>();
        let value = match s.op {
            OneHot | OneHotAs | OneHotFill => {
                let (dim, ignore, bits) = match s.params {
                    OpParams::Count(_) => (-1, None, None),
                    OpParams::OneHotAs {
                        dim, ignore_index, ..
                    } => (dim, ignore_index, None),
                    OpParams::OneHotFill {
                        dim,
                        ignore_index,
                        on_value,
                        off_value,
                        ..
                    } => (
                        dim,
                        ignore_index,
                        Some((scalar_bits(on_value), scalar_bits(off_value))),
                    ),
                    _ => return Err(invalid("expected one-hot options")),
                };
                let axis = crate::tensor::resolve_axis(dim, out.len())?;
                let labels = b.i64_value(x, shape);
                let it = labels.get_type(b.ctx);
                let zero = b.splat(it, 0);
                let size = b.splat(it, out[axis] as u64);
                let low = b.cmp(labels, zero, I64, Dir::Lt)?;
                let high = b.cmp(labels, size, I64, Dir::Ge)?;
                let pred = low.get_type(b.ctx);
                let mut bad = emit!(b, OrOp, low, high, pred);
                // A sentinel outside the class range produces an all-off slice.
                let labels = if let Some(skip) = ignore {
                    let skip = b.splat(it, skip as u64);
                    let active = b.cmp(labels, skip, I64, Dir::Ne)?;
                    bad = emit!(b, AndOp, bad, active, pred);
                    emit!(b, SelectOp, active, labels, size, it)
                } else {
                    labels
                };
                b.check(bad, shape, RuntimeCheck::InvalidClass)?;
                let full = tensor(b.ctx, out, element(I64));
                let expanded = emit!(
                    b,
                    BroadcastInDimOp,
                    labels,
                    full,
                    (0..out.len()).filter(|&i| i != axis).collect()
                );
                let index = emit!(b, IotaOp, full, axis);
                let matches = b.cmp(expanded, index, I64, Dir::Eq)?;
                let (on, off) = if self.args.len() == 3 {
                    (
                        emit!(b, BroadcastInDimOp, self.args[1], ty, vec![]),
                        emit!(b, BroadcastInDimOp, self.args[2], ty, vec![]),
                    )
                } else if let Some((on, off)) = bits {
                    (b.splat(ty, on), b.splat(ty, off))
                } else {
                    (b.number(ty, self.specs[dst].dtype, 1.), b.splat(ty, 0))
                };
                emit!(b, SelectOp, matches, on, off, ty)
            }
            LengthsToMask => {
                let OpParams::LengthsToMask { side, .. } = s.params else {
                    return Err(invalid("expected lengths options"));
                };
                let lengths = b.i64_value(x, shape);
                let it = lengths.get_type(b.ctx);
                let zero = b.splat(it, 0);
                let width = b.splat(it, out[1] as u64);
                let low = b.cmp(lengths, zero, I64, Dir::Lt)?;
                let high = b.cmp(lengths, width, I64, Dir::Gt)?;
                b.check(low, shape, RuntimeCheck::NegativeLength)?;
                b.check(high, shape, RuntimeCheck::ExcessLength)?;
                let (edge, dir) = if side == crate::PaddingSide::Left {
                    (emit!(b, SubtractOp, width, lengths, it), Dir::Ge)
                } else {
                    (lengths, Dir::Lt)
                };
                let full = tensor(b.ctx, out, element(I64));
                let bound = emit!(b, BroadcastInDimOp, edge, full, vec![0]);
                let index = emit!(b, IotaOp, full, 1);
                let mask = b.cmp(index, bound, I64, dir)?;
                emit!(b, ConvertOp, mask, ty)
            }
            MaskSelect => {
                let j = s.inputs[1];
                let common = self.specs[i]
                    .shape
                    .broadcast_shape_binary_op(&self.specs[j].shape)?;
                let dims = common.dims().iter().map(|&v| v as i64).collect::<Vec<_>>();
                let data = b.broadcast(x, shape, &dims, d)?;
                let mask = b.broadcast(self.args[1], &self.shapes[j], &dims, U8)?;
                b.compact_mask(data, mask, &dims, d, out[0])?
            }
            Argwhere | Nonzero => {
                let hits = out[0];
                let nonzero = b.nonzero_mask(x, shape, d)?;
                let indices = b.compact_offsets(nonzero, n, hits)?;
                let t = indices.get_type(b.ctx);
                let mut columns = Vec::new();
                let mut stride = 1;
                for axis in (0..shape.len()).rev() {
                    let width = b.splat(t, shape[axis].max(1) as u64);
                    let step = b.splat(t, stride);
                    let q = emit!(b, DivideOp, indices, step, t);
                    let coord = emit!(b, RemainderOp, q, width, t);
                    stride = stride.saturating_mul(shape[axis].max(1) as u64);
                    if s.op == Nonzero {
                        self.values[dst + axis] = Some(coord)
                    } else {
                        let col = tensor(b.ctx, &[hits, 1], element(I64));
                        columns.push(emit!(b, ReshapeOp, coord, col));
                    }
                }
                if s.op == Nonzero {
                    return Ok(());
                }
                columns.reverse();
                if columns.is_empty() {
                    b.splat(ty, 0)
                } else {
                    emit!(b, ConcatenateOp, columns, ty, 1)
                }
            }
            UniqueWithCounts => {
                let (keys, counts) = b.unique_counts(x, n, d, out[0])?;
                return self.finish(keys, Some(counts));
            }
            Histogram | BinCount => {
                let (counts, edges) =
                    b.count_bins(s, &self.args, shape, d, out[0], self.specs[dst].dtype)?;
                return self.finish(counts, edges);
            }
            _ => return Err(invalid("unsupported mask or count operation")),
        };
        self.finish(value, None)
    }
}
impl Lower<'_> {
    pub(super) fn nonzero_mask(&mut self, x: Value, shape: &[i64], d: DType) -> Result<Value> {
        let (x, kind) = self.order_key(x, shape, d, false)?;
        let zero = self.splat(x.get_type(self.ctx), 0);
        self.cmp(x, zero, kind, Dir::Ne)
    }

    pub(super) fn compact_mask(
        &mut self,
        data: Value,
        mask: Value,
        shape: &[i64],
        d: DType,
        hits: i64,
    ) -> Result<Value> {
        let n = shape.iter().product();
        let pred = self.mask(mask, shape, shape)?;
        let offsets = self.compact_offsets(pred, n, hits)?;
        Ok(self.flat_gather(data, n, offsets, &[hits], d))
    }

    // Scatter row-major offsets, dropping unselected elements via the
    // out-of-bounds sentinel. The exclusive ranks of all hits are unique.
    fn compact_offsets(&mut self, pred: Value, n: i64, hits: i64) -> Result<Value> {
        let it = tensor(self.ctx, &[n], element(I64));
        let out = tensor(self.ctx, &[hits], element(I64));
        let result = self.splat(out, 0);
        if n == 0 {
            return Ok(result);
        }
        let pt = tensor(self.ctx, &[n], ElementType::I1);
        let pred = emit!(self, ReshapeOp, pred, pt);
        let flags = emit!(self, ConvertOp, pred, it);
        let prefix = self.prefix_sum(flags, n);
        self.check_size(prefix, n, hits)?;
        if hits == 0 {
            return Ok(result);
        }
        let rank = emit!(self, SubtractOp, prefix, flags, it);
        let sentinel = self.splat(it, hits as u64);
        let pos = emit!(self, SelectOp, pred, rank, sentinel, it);
        let idx = emit!(self, IotaOp, it, 0);
        self.flat_scatter(result, pos, idx, I64, Max)
    }

    fn check_size(&mut self, prefix: Value, n: i64, hits: i64) -> Result<()> {
        let total = self.range(prefix, &[n], 0, n - 1, n, I64);
        let expected = self.splat(total.get_type(self.ctx), hits as u64);
        let mismatch = self.cmp(total, expected, I64, Dir::Ne)?;
        self.check(mismatch, &[1], RuntimeCheck::DynamicShape)
    }

    fn unique_counts(&mut self, x: Value, n: i64, d: DType, k: i64) -> Result<(Value, Value)> {
        let flat = tensor(self.ctx, &[n], element(d));
        let it = tensor(self.ctx, &[n], element(I64));
        let v = emit!(self, ReshapeOp, x, flat);
        let ones = self.splat(it, 1);
        if n <= 1 {
            return Ok((v, ones));
        }
        let (sorted, _) = self.stable_sort(v, &[n], d, 0, false)?;
        let (keys, kind) = self.order_key(sorted, &[n], d, false)?;
        let a = self.range(keys, &[n], 0, 0, n - 1, kind);
        let b = self.range(keys, &[n], 0, 1, n, kind);
        let changed = self.cmp(a, b, kind, Dir::Ne)?;
        let tail = tensor(self.ctx, &[n - 1], element(I64));
        let flags = emit!(self, ConvertOp, changed, tail);
        let head = self.splat(tensor(self.ctx, &[1], element(I64)), 1);
        let flags = emit!(self, ConcatenateOp, vec![head, flags], it, 0);
        let ranks = self.prefix_sum(flags, n);
        self.check_size(ranks, n, k)?;
        let groups = emit!(self, SubtractOp, ranks, ones, it);
        let out = tensor(self.ctx, &[k], element(I64));
        let zero = self.splat(out, 0);
        let counts = self.flat_scatter(zero, groups, ones, I64, Sum)?;
        let end = self.prefix_sum(counts, k);
        let start = emit!(self, SubtractOp, end, counts, out);
        Ok((self.flat_gather(sorted, n, start, &[k], d), counts))
    }

    fn count_bins(
        &mut self,
        s: &Step,
        args: &[Value],
        shape: &[i64],
        d: DType,
        k: i64,
        dst: DType,
    ) -> Result<(Value, Option<Value>)> {
        let n = shape.iter().product();
        let t = tensor(self.ctx, &[n], element(d));
        let data = emit!(self, ReshapeOp, args[0], t);
        let it = tensor(self.ctx, &[n], element(I64));
        let zero = self.splat(it, 0);
        let limit = self.splat(it, k as u64);
        let (idx, edges) = if let OpParams::Histogram { range, .. } = s.params {
            let v = self.wide(data, &[n]);
            let edges = self.bin_edges(v, n, k, range)?;
            // Binary search the actual rounded edges so values exactly at
            // interior boundaries always enter the higher bin.
            let mut left = zero;
            let mut right = limit;
            let two = self.splat(it, 2);
            for _ in 0..(k as u64).ilog2() + 1 {
                let sum = emit!(self, AddOp, left, right, it);
                let mid = emit!(self, DivideOp, sum, two, it);
                let edge = self.flat_gather(edges, k + 1, mid, &[n], F64);
                let hit = self.cmp(v, edge, F64, Dir::Ge)?;
                left = emit!(self, SelectOp, hit, mid, left, it);
                right = emit!(self, SelectOp, hit, right, mid, it);
            }
            let lo = self.flat_gather(edges, k + 1, zero, &[n], F64);
            let hi = self.flat_gather(edges, k + 1, limit, &[n], F64);
            let lower = self.cmp(v, lo, F64, Dir::Ge)?;
            let upper = self.cmp(v, hi, F64, Dir::Le)?;
            let valid = emit!(self, AndOp, lower, upper, lower.get_type(self.ctx));
            (emit!(self, SelectOp, valid, left, limit, it), Some(edges))
        } else {
            let idx = self.i64_value(data, &[n]);
            let low = self.cmp(idx, zero, I64, Dir::Lt)?;
            let high = self.cmp(idx, limit, I64, Dir::Ge)?;
            let bad = emit!(self, OrOp, low, high, low.get_type(self.ctx));
            self.check(bad, &[n], RuntimeCheck::InvalidBins)?;
            (idx, None)
        };
        let counts = self.splat(tensor(self.ctx, &[k], element(dst)), 0);
        if n == 0 {
            return Ok((counts, edges));
        }
        let weights = if let Some(&w) = args.get(1) {
            let ft = tensor(self.ctx, &[n], element(F64));
            let w = self.wide(w, shape);
            emit!(self, ReshapeOp, w, ft)
        } else {
            self.splat(it, 1)
        };
        Ok((self.flat_scatter(counts, idx, weights, dst, Sum)?, edges))
    }
    fn bin_edges(&mut self, v: Value, n: i64, k: i64, range: Option<(f64, f64)>) -> Result<Value> {
        let scalar = tensor(self.ctx, &[], element(F64));
        let (lo, hi) = if let Some((a, b)) = range {
            if !a.is_finite() || !b.is_finite() || a >= b {
                return Err(Error::InvalidArgument {
                    op: "histogram",
                    reason: "expected a finite increasing range",
                });
            }
            (self.number(scalar, F64, a), self.number(scalar, F64, b))
        } else {
            let ty = v.get_type(self.ctx);
            let inf = self.number(ty, F64, f64::INFINITY);
            let neg = self.number(ty, F64, f64::NEG_INFINITY);
            let abs = emit!(self, AbsOp, v, ty);
            let finite = self.cmp(abs, inf, F64, Dir::Lt)?;
            let a = emit!(self, SelectOp, finite, v, inf, ty);
            let b = emit!(self, SelectOp, finite, v, neg, ty);
            let a = self.reduce(a, &[n], F64, &[0], Min)?;
            let b = self.reduce(b, &[n], F64, &[0], Max)?;
            let empty = self.cmp(a, b, F64, Dir::Gt)?;
            let constant = self.cmp(a, b, F64, Dir::Eq)?;
            let zero = self.number(scalar, F64, 0.);
            let one = self.number(scalar, F64, 1.);
            let half = self.number(scalar, F64, 0.5);
            let delta = emit!(self, SelectOp, constant, half, zero, scalar);
            let a = emit!(self, SubtractOp, a, delta, scalar);
            let b = emit!(self, AddOp, b, delta, scalar);
            (
                emit!(self, SelectOp, empty, zero, a, scalar),
                emit!(self, SelectOp, empty, one, b, scalar),
            )
        };
        let shape = [k + 1];
        let ty = tensor(self.ctx, &shape, element(F64));
        let lo = self.broadcast(lo, &[], &shape, F64)?;
        let hi = self.broadcast(hi, &[], &shape, F64)?;
        let zero = self.number(ty, F64, 0.);
        let a = self.cmp(lo, zero, F64, Dir::Lt)?;
        let b = self.cmp(hi, zero, F64, Dir::Ge)?;
        let crosses = emit!(self, AndOp, a, b, a.get_type(self.ctx));
        let index = emit!(self, IotaOp, ty, 0);
        let width = self.number(ty, F64, k as f64);
        let t = emit!(self, DivideOp, index, width, ty);
        let diff = emit!(self, SubtractOp, hi, lo, ty);
        let scaled = emit!(self, MultiplyOp, diff, t, ty);
        let direct = emit!(self, AddOp, lo, scaled, ty);
        let one = self.number(ty, F64, 1.);
        let u = emit!(self, SubtractOp, one, t, ty);
        let a = emit!(self, MultiplyOp, u, lo, ty);
        let b = emit!(self, MultiplyOp, t, hi, ty);
        let weighted = emit!(self, AddOp, a, b, ty);
        let edges = emit!(self, SelectOp, crosses, weighted, direct, ty);
        let first = self.cmp(index, zero, F64, Dir::Eq)?;
        let last = self.cmp(index, width, F64, Dir::Eq)?;
        let edges = emit!(self, SelectOp, first, lo, edges, ty);
        let edges = emit!(self, SelectOp, last, hi, edges, ty);
        let a = self.range(edges, &shape, 0, 0, k, F64);
        let b = self.range(edges, &shape, 0, 1, k + 1, F64);
        let bad = self.cmp(a, b, F64, Dir::Ge)?;
        self.check(bad, &[k], RuntimeCheck::InvalidEdges)?;
        Ok(edges)
    }
}
