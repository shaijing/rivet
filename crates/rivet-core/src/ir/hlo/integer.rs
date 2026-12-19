//! Integer decompositions and a single ordered status for checked graphs.

use rivet_pjrt::RuntimeCheck;

use crate::OpId::*;
use crate::ir::hlo::*;

// Decide the physical signature before constructing the entry block. Use
// the same decision at emission so a proven-safe divisor needs no readback.
pub(super) fn runtime_check(s: &Step, d: DType) -> Option<RuntimeCheck> {
    if !d.is_int() {
        return None;
    }
    match (s.op, &s.params) {
        (DivScalar | FloorDivideScalar | RemainderScalar | FmodScalar, OpParams::Scalar(v))
            if scalar_bits(*v) != 0 =>
        {
            None
        }
        (
            Div | DivScalar | BroadcastDiv | RdivScalar | FloorDivide | FloorDivideScalar | Fmod
            | FmodScalar | Remainder | RemainderScalar,
            _,
        ) => Some(RuntimeCheck::DivisionByZero),
        (RoundTo, OpParams::Decimals(-19..=-1)) => Some(RuntimeCheck::RoundingOverflow),
        _ => None,
    }
}

fn bounds(d: DType) -> (i64, i64) {
    match d {
        DType::U8 => (0, u8::MAX.into()),
        DType::U32 => (0, u32::MAX.into()),
        DType::I16 => (i16::MIN.into(), i16::MAX.into()),
        DType::I32 => (i32::MIN.into(), i32::MAX.into()),
        DType::I64 => (i64::MIN, i64::MAX),
        _ => unreachable!("expected integer dtype"),
    }
}

impl Lower<'_> {
    // Reduce each predicate locally and keep the first error in program order.
    // Only one scalar leaves the module, independent of the number of checks.
    pub(super) fn check(&mut self, bad: Value, shape: &[i64], kind: RuntimeCheck) -> Result<()> {
        let ty = tensor(self.ctx, shape, ElementType::I32);
        let scalar = tensor(self.ctx, &[], ElementType::I32);
        let zero = self.splat(scalar, 0);
        let flags = emit!(self, ConvertOp, bad, ty);
        let any = self.reduce(
            flags,
            shape,
            DType::I32,
            &(0..shape.len()).collect::<Vec<_>>(),
            Max,
        )?;
        let failed = self.cmp(any, zero, DType::I32, Dir::Gt)?;
        let code = self.splat(scalar, kind as u64);
        let next = emit!(self, SelectOp, failed, code, zero, scalar);
        self.status = Some(if let Some(old) = self.status {
            let ok = self.cmp(old, zero, DType::I32, Dir::Eq)?;
            emit!(self, SelectOp, ok, next, old, scalar)
        } else {
            next
        });
        Ok(())
    }

    pub(super) fn affine_constant(&mut self, ty: TypeHandle, d: DType, v: f64) -> Value {
        if d.is_float() {
            return self.number(ty, d, v);
        }
        let (lo, hi) = bounds(d);
        let bits = (v as i64).clamp(lo, hi) as u64;
        self.splat(ty, bits & (u64::MAX >> (64 - d.size_in_bytes() * 8)))
    }

    pub(super) fn integer_div(
        &mut self,
        step: &Step,
        x: Value,
        y: Value,
        d: DType,
        shape: &[i64],
    ) -> Result<Value> {
        let ty = x.get_type(self.ctx);
        let zero = self.splat(ty, 0);
        let one = self.splat(ty, 1);
        let bad = self.cmp(y, zero, d, Dir::Eq)?;
        let op = step.op;
        if let Some(kind) = runtime_check(step, d) {
            self.check(bad, shape, kind)?;
        }
        let pred = bad.get_type(self.ctx);
        let signed = bounds(d).0 < 0;
        // MIN / -1 wraps to MIN and its remainder is zero, just as for
        // MIN / 1. Keep both undefined operations out of the HLO graph.
        let replace = if signed {
            let min = self.identity(ty, d, Max);
            let minus_one = emit!(self, NegateOp, one, ty);
            let a = self.cmp(x, min, d, Dir::Eq)?;
            let b = self.cmp(y, minus_one, d, Dir::Eq)?;
            let overflow = emit!(self, AndOp, a, b, pred);
            emit!(self, OrOp, bad, overflow, pred)
        } else {
            bad
        };
        let y = emit!(self, SelectOp, replace, one, y, ty);
        let floor = matches!(op, FloorDivide | FloorDivideScalar);
        if matches!(op, Div | DivScalar | BroadcastDiv | RdivScalar) || floor && !signed {
            return Ok(emit!(self, DivideOp, x, y, ty));
        }
        let rem = emit!(self, RemainderOp, x, y, ty);
        if !signed || matches!(op, Fmod | FmodScalar) {
            return Ok(rem);
        }
        let nz = self.cmp(rem, zero, d, Dir::Ne)?;
        let rn = self.cmp(rem, zero, d, Dir::Lt)?;
        let yn = self.cmp(y, zero, d, Dir::Lt)?;
        let diff = emit!(self, XorOp, rn, yn, pred);
        let adjust = emit!(self, AndOp, diff, nz, pred);
        Ok(if floor {
            let q = emit!(self, DivideOp, x, y, ty);
            let delta = emit!(self, ConvertOp, adjust, ty);
            emit!(self, SubtractOp, q, delta, ty)
        } else {
            let sum = emit!(self, AddOp, rem, y, ty);
            emit!(self, SelectOp, adjust, sum, rem, ty)
        })
    }

    pub(super) fn i64_value(&mut self, x: Value, shape: &[i64]) -> Value {
        let ty = tensor(self.ctx, shape, ElementType::I64);
        if x.get_type(self.ctx) == ty {
            x
        } else {
            emit!(self, ConvertOp, x, ty)
        }
    }

    pub(super) fn integer_round(
        &mut self,
        x: Value,
        shape: &[i64],
        d: DType,
        n: i32,
    ) -> Result<Value> {
        if n >= 0 {
            return Ok(x);
        }
        let out = x.get_type(self.ctx);
        if n < -19 {
            return Ok(self.splat(out, 0));
        }
        let v = self.i64_value(x, shape);
        let ty = v.get_type(self.ctx);
        let zero = self.splat(ty, 0);
        let one = self.splat(ty, 1);
        let scale = 10u64.pow(n.unsigned_abs());
        let half = self.splat(ty, scale / 2);
        let int = DType::I64;
        if scale > i64::MAX as u64 {
            // 10^19 is outside i64. Ties round to zero, larger magnitudes overflow.
            let neg = emit!(self, NegateOp, half, ty);
            let low = self.cmp(v, neg, int, Dir::Lt)?;
            let high = self.cmp(v, half, int, Dir::Gt)?;
            let bad = emit!(self, OrOp, low, high, low.get_type(self.ctx));
            self.check(bad, shape, RuntimeCheck::RoundingOverflow)?;
            return Ok(self.splat(out, 0));
        }
        let divisor = self.splat(ty, scale);
        let q = emit!(self, DivideOp, v, divisor, ty);
        let r = emit!(self, RemainderOp, v, divisor, ty);
        let abs = emit!(self, AbsOp, r, ty);
        let gt = self.cmp(abs, half, int, Dir::Gt)?;
        let eq = self.cmp(abs, half, int, Dir::Eq)?;
        let pred = eq.get_type(self.ctx);
        let bit = emit!(self, AndOp, q, one, ty);
        let odd = self.cmp(bit, one, int, Dir::Eq)?;
        let tie = emit!(self, AndOp, eq, odd, pred);
        let up = emit!(self, OrOp, gt, tie, pred);
        let neg = self.cmp(v, zero, int, Dir::Lt)?;
        let minus = emit!(self, NegateOp, one, ty);
        let sign = emit!(self, SelectOp, neg, minus, one, ty);
        let delta = emit!(self, SelectOp, up, sign, zero, ty);
        let rounded = emit!(self, AddOp, q, delta, ty);
        let (lo, hi) = bounds(d);
        let low = self.splat(ty, (lo / scale as i64) as u64);
        let high = self.splat(ty, (hi / scale as i64) as u64);
        let a = self.cmp(rounded, low, int, Dir::Lt)?;
        let b = self.cmp(rounded, high, int, Dir::Gt)?;
        let bad = emit!(self, OrOp, a, b, pred);
        self.check(bad, shape, RuntimeCheck::RoundingOverflow)?;
        let result = emit!(self, MultiplyOp, rounded, divisor, ty);
        Ok(emit!(self, ConvertOp, result, out))
    }

    pub(super) fn integer_close(
        &mut self,
        a: Value,
        b: Value,
        shape: &[i64],
        p: &OpParams,
        args: &[Value],
    ) -> Result<Value> {
        let OpParams::Close { rtol, atol, .. } = *p else {
            return Err(invalid("expected tolerances"));
        };
        if !rtol.is_finite() || !atol.is_finite() || rtol < 0. || atol < 0. {
            return Err(Error::InvalidTolerance);
        }
        let a = self.i64_value(a, shape);
        let b = self.i64_value(b, shape);
        let ty = a.get_type(self.ctx);
        if args.is_empty() && atol == 0. && rtol == 0. {
            return self.cmp(a, b, DType::I64, Dir::Eq);
        }
        let hi = emit!(self, MaximumOp, a, b, ty);
        let lo = emit!(self, MinimumOp, a, b, ty);
        let distance = emit!(self, SubtractOp, hi, lo, ty);
        // Compare full-width unsigned distances in signed order by flipping
        // the high bit. Only the tolerance computation uses floating point.
        let top = self.splat(ty, 1 << 63);
        let distance = emit!(self, XorOp, distance, top, ty);
        let b = self.wide(b, shape);
        let ft = b.get_type(self.ctx);
        let mag = emit!(self, AbsOp, b, ft);
        let r = self.scalar_or_literal(ft, DType::F64, rtol, args.first());
        let t = self.scalar_or_literal(ft, DType::F64, atol, args.get(1));
        let rel = emit!(self, MultiplyOp, mag, r, ft);
        let limit = emit!(self, AddOp, t, rel, ft);
        let split = self.number(ft, DType::F64, (1u64 << 63) as f64);
        let high = self.cmp(limit, split, DType::F64, Dir::Ge)?;
        let upper = emit!(self, SubtractOp, limit, split, ft);
        let mag = emit!(self, SelectOp, high, upper, limit, ft);
        let raw = emit!(self, ConvertOp, mag, ty);
        let low = emit!(self, XorOp, raw, top, ty);
        let threshold = emit!(self, SelectOp, high, raw, low, ty);
        self.cmp(distance, threshold, DType::I64, Dir::Le)
    }
}

impl Lower<'_> {
    pub(super) fn integer_mean(
        &mut self,
        s: &Step,
        args: &[Value],
        specs: &[TensorSpec],
        out: TypeHandle,
    ) -> Result<Value> {
        let a = &specs[s.inputs[0]];
        let masked = s.op == MaskedMean;
        let shape = if masked {
            a.shape
                .broadcast_shape_binary_op(&specs[s.inputs[1]].shape)?
        } else {
            a.shape.clone()
        };
        let axes = crate::tensor::ops::infer::reduction_plan(
            s.op,
            shape.dims(),
            &s.params.infer_options(),
        )?
        .axes;
        let dims = |s: &TensorSpec| s.dims().iter().map(|&n| n as i64).collect::<Vec<_>>();
        let full = shape.dims().iter().map(|&n| n as i64).collect::<Vec<_>>();
        let x = self.broadcast(args[0], &dims(a), &full, a.dtype)?;
        let mask = if masked {
            Some(self.mask(args[1], &dims(&specs[s.inputs[1]]), &full)?)
        } else {
            None
        };
        self.exact_mean(x, a.dtype, &full, &axes, mask, out)
    }

    pub(super) fn exact_mean(
        &mut self,
        x: Value,
        d: DType,
        full: &[i64],
        axes: &[usize],
        mask: Option<Value>,
        out: TypeHandle,
    ) -> Result<Value> {
        if full.contains(&0) {
            return Ok(self.splat(out, 0));
        }
        let width = axes
            .iter()
            .try_fold(1i64, |n, &i| n.checked_mul(full[i]))
            .ok_or(Error::ShapeElementCountOverflow)?;
        let reduced = full
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (!axes.contains(&i)).then_some(n))
            .collect::<Vec<_>>();
        let ty = tensor(self.ctx, &reduced, ElementType::I64);
        let mut v = self.i64_value(x, full);
        let input = v.get_type(self.ctx);
        let one = self.splat(ty, 1);
        let zero = self.splat(ty, 0);
        let int = DType::I64;
        let n = if let Some(valid) = mask {
            let fill = self.splat(input, 0);
            v = emit!(self, SelectOp, valid, v, fill, input);
            let counts = emit!(self, ConvertOp, valid, input);
            let count = self.reduce(counts, full, int, axes, Sum)?;
            emit!(self, MaximumOp, count, one, ty)
        } else {
            self.splat(ty, width as u64)
        };

        // Divide signed digits from high to low. Each digit sum and the
        // previous remainder times the radix fit in half an i64, even for
        // arbitrary reduction trees. Small inputs need only one reduction.
        let (lo, hi) = bounds(d);
        let mut limit = lo.unsigned_abs().max(hi as u64);
        let safe = i64::MAX as u64 / width as u64;
        let mut digits = Vec::new();
        let mut radix = 1;
        if width > 1 && limit > safe {
            if safe < 4 {
                return Err(Error::ShapeElementCountOverflow);
            }
            radix = 1u64 << ((safe / 2).ilog2());
            let base = self.splat(input, radix);
            while limit > safe {
                let digit = emit!(self, RemainderOp, v, base, input);
                digits.push(self.reduce(digit, full, int, axes, Sum)?);
                v = emit!(self, DivideOp, v, base, input);
                limit /= radix;
            }
        }
        let mut total = self.reduce(v, full, int, axes, Sum)?;
        let mut q = emit!(self, DivideOp, total, n, ty);
        if !digits.is_empty() {
            let base = self.splat(ty, radix);
            for digit in digits.into_iter().rev() {
                let rem = emit!(self, RemainderOp, total, n, ty);
                let carry = emit!(self, MultiplyOp, rem, base, ty);
                total = emit!(self, AddOp, carry, digit, ty);
                let part = emit!(self, DivideOp, total, n, ty);
                let prefix = emit!(self, MultiplyOp, q, base, ty);
                q = emit!(self, AddOp, prefix, part, ty);
            }
            // Mixed signs can leave a fractional part pointing toward zero.
            let rem = emit!(self, RemainderOp, total, n, ty);
            let pos = self.cmp(q, zero, int, Dir::Gt)?;
            let neg = self.cmp(q, zero, int, Dir::Lt)?;
            let rp = self.cmp(rem, zero, int, Dir::Gt)?;
            let rn = self.cmp(rem, zero, int, Dir::Lt)?;
            let pred = pos.get_type(self.ctx);
            let dec = emit!(self, AndOp, pos, rn, pred);
            let inc = emit!(self, AndOp, neg, rp, pred);
            let sub = emit!(self, ConvertOp, dec, ty);
            let add = emit!(self, ConvertOp, inc, ty);
            q = emit!(self, SubtractOp, q, sub, ty);
            q = emit!(self, AddOp, q, add, ty);
        }
        let target = tensor(self.ctx, &reduced, element(d));
        let y = emit!(self, ConvertOp, q, target);
        Ok(emit!(self, ReshapeOp, y, out))
    }
}
