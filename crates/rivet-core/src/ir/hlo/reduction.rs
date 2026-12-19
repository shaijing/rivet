//! Group reductions and inclusive prefix scans over statically known axes.

use crate::OpId::*;
use crate::ir::hlo::*;

impl Lower<'_> {
    pub(super) fn identity(&mut self, ty: TypeHandle, d: DType, op: OpId) -> Value {
        if op == Prod {
            return self.number(ty, d, 1.);
        }
        if !matches!(op, Min | Max) {
            return self.splat(ty, 0);
        }
        if d.is_float() {
            return self.number(
                ty,
                d,
                if op == Min {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                },
            );
        }
        let bits = d.size_in_bytes() * 8;
        let high = 1u64 << (bits - 1);
        let unsigned = matches!(d, DType::U8 | DType::U32);
        self.splat(
            ty,
            match (op, unsigned) {
                (Min, true) => high * 2 - 1,
                (Min, false) => high - 1,
                (_, true) => 0,
                (_, false) => high,
            },
        )
    }

    pub(super) fn expand_group(
        &mut self,
        x: Value,
        axes: &[usize],
        shape: &[i64],
        ty: TypeHandle,
    ) -> Value {
        let dims = (0..shape.len()).filter(|i| !axes.contains(i)).collect();
        emit!(self, BroadcastInDimOp, x, ty, dims)
    }

    pub(super) fn softmax(
        &mut self,
        x: Value,
        shape: &[i64],
        d: DType,
        axis: usize,
        mask: Option<Value>,
        log: bool,
    ) -> Result<Value> {
        let ty = x.get_type(self.ctx);
        let zero = self.splat(ty, 0);
        let neg_inf = self.number(ty, d, f64::NEG_INFINITY);
        let x = if let Some(m) = mask {
            emit!(self, SelectOp, m, x, neg_inf, ty)
        } else {
            x
        };
        let max = self.reduce(x, shape, d, &[axis], Max)?;
        let max = self.expand_group(max, &[axis], shape, ty);
        let centered = emit!(self, SubtractOp, x, max, ty);
        // Share probability equally among infinite maxima, including all -inf.
        let abs = emit!(self, AbsOp, max, ty);
        let inf = self.number(ty, d, f64::INFINITY);
        let infinite = self.cmp(abs, inf, d, Dir::Eq)?;
        let winner = self.cmp(x, max, d, Dir::Eq)?;
        let special = emit!(self, SelectOp, winner, zero, neg_inf, ty);
        let centered = emit!(self, SelectOp, infinite, special, centered, ty);
        let exp = emit!(self, ExponentialOp, centered, ty);
        let exp = if let Some(m) = mask {
            emit!(self, SelectOp, m, exp, zero, ty)
        } else {
            exp
        };
        let sum = self.reduce(exp, shape, d, &[axis], Sum)?;
        if log {
            let log = emit!(self, LogOp, sum, sum.get_type(self.ctx));
            let log = self.expand_group(log, &[axis], shape, ty);
            return Ok(emit!(self, SubtractOp, centered, log, ty));
        }
        let sum = self.expand_group(sum, &[axis], shape, ty);
        let y = emit!(self, DivideOp, exp, sum, ty);
        Ok(if let Some(m) = mask {
            emit!(self, SelectOp, m, y, zero, ty)
        } else {
            y
        })
    }

    pub(super) fn statistics(
        &mut self,
        s: &Step,
        x: Value,
        spec: &TensorSpec,
        shape: &[i64],
        out: TypeHandle,
    ) -> Result<(Value, Option<Value>)> {
        let plan = crate::tensor::ops::infer::reduction_plan(
            s.op,
            spec.dims(),
            &s.params.infer_options(),
        )?;
        let axes = &plan.axes;
        let d = spec.dtype;
        let ty = x.get_type(self.ctx);
        let mut second = None;
        let y = match s.op {
            ArgMin | ArgMax | ArgMinKeepdim | ArgMaxKeepdim | MinWithIndices | MaxWithIndices => {
                let kind = if matches!(s.op, ArgMin | ArgMinKeepdim | MinWithIndices) {
                    Min
                } else {
                    Max
                };
                let extreme = self.reduce(x, shape, d, axes, kind)?;
                let value = extreme;
                let extreme = self.expand_group(extreme, axes, shape, ty);
                let mut matches = self.cmp(x, extreme, d, Dir::Eq)?;
                if d.is_float() {
                    let nan = self.cmp(x, x, d, Dir::Ne)?;
                    matches = emit!(self, OrOp, matches, nan, nan.get_type(self.ctx));
                }
                let indices = tensor(self.ctx, shape, ElementType::I64);
                let iota = emit!(self, IotaOp, indices, axes[0]);
                let end = self.splat(indices, shape[axes[0]] as u64);
                let candidates = emit!(self, SelectOp, matches, iota, end, indices);
                let index = self.reduce(candidates, shape, DType::I64, axes, Min)?;
                if matches!(s.op, MinWithIndices | MaxWithIndices) {
                    let dims = plan
                        .shape
                        .dims()
                        .iter()
                        .map(|&n| n as i64)
                        .collect::<Vec<_>>();
                    let ty = tensor(self.ctx, &dims, ElementType::I64);
                    second = Some(emit!(self, ReshapeOp, index, ty));
                    value
                } else {
                    index
                }
            }
            Norm if d.is_float() => {
                if shape.contains(&0) {
                    return Ok((self.splat(out, 0), None));
                }
                let abs = emit!(self, AbsOp, x, ty);
                let scale = self.reduce(abs, shape, d, axes, Max)?;
                let expanded = self.expand_group(scale, axes, shape, ty);
                let normalized = emit!(self, DivideOp, x, expanded, ty);
                let squares = emit!(self, MultiplyOp, normalized, normalized, ty);
                let sum = self.reduce(squares, shape, d, axes, Sum)?;
                let root = emit!(self, SqrtOp, sum, out);
                let value = emit!(self, MultiplyOp, scale, root, out);
                let zero = self.splat(out, 0);
                let inf = self.number(out, d, f64::INFINITY);
                let empty = self.cmp(scale, zero, d, Dir::Eq)?;
                let infinite = self.cmp(scale, inf, d, Dir::Eq)?;
                let special = emit!(self, OrOp, empty, infinite, empty.get_type(self.ctx));
                emit!(self, SelectOp, special, scale, value, out)
            }
            LogSumExp | LogSumExpKeepdim | LogSumExpDims if d.is_float() => {
                if axes.is_empty() {
                    return Ok((x, None));
                }
                let max = self.reduce(x, shape, d, axes, Max)?;
                let reduced = max.get_type(self.ctx);
                let expanded = self.expand_group(max, axes, shape, ty);
                let centered = emit!(self, SubtractOp, x, expanded, ty);
                let exp = emit!(self, ExponentialOp, centered, ty);
                let sum = self.reduce(exp, shape, d, axes, Sum)?;
                let log = emit!(self, LogOp, sum, reduced);
                let value = emit!(self, AddOp, max, log, reduced);
                let abs = emit!(self, AbsOp, max, reduced);
                let inf = self.number(reduced, d, f64::INFINITY);
                let infinite = self.cmp(abs, inf, d, Dir::Eq)?;
                emit!(self, SelectOp, infinite, max, value, reduced)
            }
            Var | VarMean | VarKeepdim | VarDims | VarMeanDims | VarWithCorrection | Std
            | StdMean | StdKeepdim | StdDims | StdMeanDims | StdWithCorrection => {
                let (stat, mean) = self.moments(
                    x,
                    shape,
                    d,
                    axes,
                    plan.correction,
                    matches!(
                        s.op,
                        Std | StdWithCorrection | StdKeepdim | StdDims | StdMean | StdMeanDims
                    ),
                )?;
                if matches!(s.op, VarMean | VarMeanDims | StdMean | StdMeanDims) {
                    second = Some(emit!(self, ReshapeOp, mean, out));
                }
                stat
            }
            _ => return Err(Error::Ir(format!("unsupported rivet.{} for {d:?}", s.op))),
        };
        Ok((emit!(self, ReshapeOp, y, out), second))
    }

    // Compute the mean and centered sum of squares in a shifted coordinate
    // system. This retains small deviations even if the mean itself rounds.
    fn moments(
        &mut self,
        x: Value,
        shape: &[i64],
        d: DType,
        axes: &[usize],
        correction: usize,
        std_dev: bool,
    ) -> Result<(Value, Value)> {
        use crate::DType::F64;
        let dims = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (!axes.contains(&i)).then_some(n))
            .collect::<Vec<_>>();
        let result = tensor(self.ctx, &dims, element(d));
        let group = tensor(self.ctx, &dims, ElementType::F64);
        let work = tensor(self.ctx, shape, ElementType::F64);
        let count = axes.iter().map(|&i| shape[i] as usize).product::<usize>();
        let n = self.number(group, F64, count as f64);
        let (shifted, origin) = if d.is_int() {
            // Subtract the exact truncated mean before conversion. Opposite
            // signs can overflow i64, but then float subtraction cannot cancel.
            let mean = self.exact_mean(x, d, shape, axes, None, result)?;
            let a = self.i64_value(x, shape);
            let it = a.get_type(self.ctx);
            let center = self.i64_value(mean, &dims);
            let b = self.expand_group(center, axes, shape, it);
            let diff = emit!(self, SubtractOp, a, b, it);
            let mut delta = self.wide(diff, shape);
            if d == DType::I64 {
                let bits = emit!(self, XorOp, a, b, it);
                let zero = self.splat(it, 0);
                let opposite = self.cmp(bits, zero, d, Dir::Lt)?;
                let av = self.wide(a, shape);
                let bv = self.wide(b, shape);
                let large = emit!(self, SubtractOp, av, bv, work);
                delta = emit!(self, SelectOp, opposite, large, delta, work);
            }
            (delta, mean)
        } else {
            let wide = self.wide(x, shape);
            let mut end = shape.to_vec();
            for &i in axes {
                end[i] = 1;
            }
            let slice = tensor(self.ctx, &end, ElementType::F64);
            let first = emit!(
                self,
                SliceOp,
                wide,
                slice,
                vec![0; shape.len()],
                end.into_iter().map(|n| n as u64).collect(),
                vec![1; shape.len()]
            );
            let first = emit!(self, ReshapeOp, first, group);
            let anchor = self.expand_group(first, axes, shape, work);
            (emit!(self, SubtractOp, wide, anchor, work), first)
        };
        let total = self.reduce(shifted, shape, F64, axes, Sum)?;
        let offset = emit!(self, DivideOp, total, n, group);
        let center = self.expand_group(offset, axes, shape, work);
        let mut centered = emit!(self, SubtractOp, shifted, center, work);
        let mean = if d.is_int() {
            origin
        } else {
            let mean = emit!(self, AddOp, origin, offset, group);
            // Opposite finite extremes can overflow when subtracting the
            // anchor. Fall back to a prescaled mean and center the original
            // values. Actual infinities still give NaN dispersion.
            let abs = emit!(self, AbsOp, offset, group);
            let inf = self.number(group, F64, f64::INFINITY);
            let finite = self.cmp(abs, inf, F64, Dir::Lt)?;
            let wide = self.wide(x, shape);
            let width = self.number(work, F64, count as f64);
            let scaled = emit!(self, DivideOp, wide, width, work);
            let plain = self.reduce(scaled, shape, F64, axes, Sum)?;
            let mean = emit!(self, SelectOp, finite, mean, plain, group);
            if d == F64 {
                let fallback = self.expand_group(plain, axes, shape, work);
                let direct = emit!(self, SubtractOp, wide, fallback, work);
                let valid = self.expand_group(
                    finite,
                    axes,
                    shape,
                    tensor(self.ctx, shape, ElementType::I1),
                );
                centered = emit!(self, SelectOp, valid, centered, direct, work);
            }
            emit!(self, ConvertOp, mean, result)
        };
        let squares = emit!(self, MultiplyOp, centered, centered, work);
        let total = self.reduce(squares, shape, F64, axes, Sum)?;
        let denom = self.number(group, F64, (count - correction) as f64);
        let mut stat = emit!(self, DivideOp, total, denom, group);
        if std_dev {
            stat = emit!(self, SqrtOp, stat, group);
        }
        Ok((emit!(self, ConvertOp, stat, result), mean))
    }

    pub(super) fn range(
        &mut self,
        x: Value,
        shape: &[i64],
        axis: usize,
        start: i64,
        end: i64,
        d: DType,
    ) -> Value {
        let mut dims = shape.to_vec();
        dims[axis] = end - start;
        let ty = tensor(self.ctx, &dims, element(d));
        let mut starts = vec![0; shape.len()];
        let mut ends: Vec<_> = shape.iter().map(|&v| v as u64).collect();
        starts[axis] = start as u64;
        ends[axis] = end as u64;
        emit!(self, SliceOp, x, ty, starts, ends, vec![1; shape.len()])
    }

    // Combine adjacent partial prefixes in log2(width) stages. Each stage
    // carries the original index of the first winning element along with it.
    pub(super) fn scan(
        &mut self,
        s: &Step,
        mut x: Value,
        spec: &TensorSpec,
        shape: &[i64],
    ) -> Result<(Value, Option<Value>)> {
        if shape.is_empty() && s.op == Cumsum {
            return Ok((x, None));
        }
        let OpParams::Dim(dim) = s.params else {
            return Err(invalid("missing scan axis"));
        };
        let axis = crate::tensor::resolve_axis(dim, shape.len())?;
        let d = spec.dtype;
        let ty = x.get_type(self.ctx);
        let idx = tensor(self.ctx, shape, ElementType::I64);
        let mut index = matches!(s.op, Cummin | Cummax).then(|| emit!(self, IotaOp, idx, axis));
        let n = shape[axis];
        let mut step = 1;
        while step < n {
            let head = self.range(x, shape, axis, 0, step, d);
            let a = self.range(x, shape, axis, 0, n - step, d);
            let b = self.range(x, shape, axis, step, n, d);
            let slice = a.get_type(self.ctx);
            let tail = if let Some(previous) = index {
                let dir = if s.op == Cummin { Dir::Le } else { Dir::Ge };
                let mut left = self.cmp(a, b, d, dir)?;
                if d.is_float() {
                    let nan = self.cmp(a, a, d, Dir::Ne)?;
                    left = emit!(self, OrOp, left, nan, nan.get_type(self.ctx));
                }
                let start = self.range(previous, shape, axis, 0, step, DType::I64);
                let ia = self.range(previous, shape, axis, 0, n - step, DType::I64);
                let ib = self.range(previous, shape, axis, step, n, DType::I64);
                let winner = emit!(self, SelectOp, left, ia, ib, ia.get_type(self.ctx));
                index = Some(emit!(self, ConcatenateOp, vec![start, winner], idx, axis));
                emit!(self, SelectOp, left, a, b, slice)
            } else if s.op == Cumsum {
                emit!(self, AddOp, a, b, slice)
            } else {
                emit!(self, MultiplyOp, a, b, slice)
            };
            x = emit!(self, ConcatenateOp, vec![head, tail], ty, axis);
            step = step.saturating_mul(2);
        }
        // The initial accumulator is +0, even for a lane beginning with -0.
        if s.op == Cumsum && d.is_float() {
            let zero = self.splat(ty, 0);
            let is_zero = self.cmp(x, zero, d, Dir::Eq)?;
            x = emit!(self, SelectOp, is_zero, zero, x, ty);
        }
        Ok((x, index))
    }
}

impl Lower<'_> {
    // Exclude invalid elements before summing, including NaNs under a false mask.
    pub(super) fn filtered_reduce(
        &mut self,
        s: &Step,
        args: &[Value],
        specs: &[TensorSpec],
        out: TypeHandle,
    ) -> Result<Value> {
        let a = &specs[s.inputs[0]];
        let d = a.dtype;
        let mask = args.len() == 2;
        let shape = if mask {
            a.shape
                .broadcast_shape_binary_op(&specs[s.inputs[1]].shape)?
        } else {
            a.shape.clone()
        };
        let plan = crate::tensor::ops::infer::reduction_plan(
            s.op,
            shape.dims(),
            &s.params.infer_options(),
        )?;
        let axes = &plan.axes;
        let dims: Vec<i64> = shape.dims().iter().map(|&v| v as i64).collect();
        let x = self.broadcast(
            args[0],
            &a.dims().iter().map(|&v| v as i64).collect::<Vec<_>>(),
            &dims,
            d,
        )?;
        let kind = match s.op {
            NanMin => Min,
            NanMax => Max,
            _ => Sum,
        };
        if !mask && d.is_int() {
            let result = self.reduce(x, &dims, d, axes, kind)?;
            return Ok(emit!(self, ReshapeOp, result, out));
        }
        let valid = if mask {
            let b = &specs[s.inputs[1]];
            let from = b.dims().iter().map(|&v| v as i64).collect::<Vec<_>>();
            self.mask(args[1], &from, &dims)?
        } else {
            self.cmp(x, x, d, Dir::Eq)?
        };
        let mean = matches!(s.op, MaskedMean | NanMean);
        let work = if mean || s.op == NanSum {
            DType::F64
        } else {
            d
        };
        let ty = tensor(self.ctx, &dims, element(work));
        let x = if work == d {
            x
        } else {
            emit!(self, ConvertOp, x, ty)
        };
        let fill = self.identity(ty, work, kind);
        let clean = emit!(self, SelectOp, valid, x, fill, ty);
        let mut value = self.reduce(clean, &dims, work, axes, kind)?;
        if mean || kind != Sum {
            let ones = emit!(self, ConvertOp, valid, ty);
            let count = self.reduce(ones, &dims, work, axes, Sum)?;
            let t = count.get_type(self.ctx);
            if mean {
                let n = if mask {
                    let one = self.number(t, work, 1.);
                    emit!(self, MaximumOp, count, one, t)
                } else {
                    count
                };
                value = emit!(self, DivideOp, value, n, t);
            } else {
                let zero = self.splat(t, 0);
                let empty = self.cmp(count, zero, work, Dir::Eq)?;
                let nan = self.number(t, work, f64::NAN);
                value = emit!(self, SelectOp, empty, nan, value, t);
            }
        }
        if work != d {
            let ty = tensor(
                self.ctx,
                &dims
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &n)| (!axes.contains(&i)).then_some(n))
                    .collect::<Vec<_>>(),
                element(d),
            );
            value = emit!(self, ConvertOp, value, ty);
        }
        Ok(emit!(self, ReshapeOp, value, out))
    }
}
