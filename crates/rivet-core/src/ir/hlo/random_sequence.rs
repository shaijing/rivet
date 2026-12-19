//! Padded joins and elementwise quantization. All random draws are explicit SSA values.

use rivet_pjrt::RuntimeCheck;

use crate::DType::{F64, I64};
use crate::ir::hlo::*;

mod sampling;

impl LoweringCall<'_, '_> {
    pub(crate) fn padded_join(self) -> Result<()> {
        let Self {
            b,
            step,
            args,
            shapes,
            types,
            values,
            specs,
            ..
        } = self;
        let slot = step.results.start;
        let out = &shapes[slot];
        let d = specs[slot].dtype;
        let (value, left) = match step.params {
            OpParams::StackPadded { fill, .. } => (fill, false),
            OpParams::PadSequence { fill, side } => (fill, side == crate::PaddingSide::Left),
            _ => return Err(invalid("expected padded join")),
        };
        let sample = tensor(b.ctx, &out[1..], element(d));
        let mut row = out.clone();
        row[0] = 1;
        let row_ty = tensor(b.ctx, &row, element(d));
        let fill = args.get(out[0] as usize).copied();
        let mut rows = Vec::with_capacity(out[0] as usize);
        let mut lengths = Vec::new();
        for (&i, x) in step.inputs.iter().zip(args).take(out[0] as usize) {
            let shape = &shapes[i];
            if step.op == OpId::PadSequence {
                lengths.push(shape[0] as u64);
            }
            let padding = out[1..]
                .iter()
                .zip(shape)
                .enumerate()
                .map(|(j, (&to, &from))| {
                    let width = (to - from) as usize;
                    if left && j == 0 {
                        (width, 0)
                    } else {
                        (0, width)
                    }
                })
                .collect();
            let y = b.padding_with_fill(
                x,
                shape,
                d,
                sample,
                &OpParams::PadConstant { padding, value },
                fill,
            )?;
            rows.push(emit!(b, ReshapeOp, y, row_ty));
        }
        values[slot] = Some(emit!(b, ConcatenateOp, rows, types[slot], 0));
        if step.op == OpId::PadSequence {
            values[slot + 1] = Some(emit!(b, ConstantOp, types[slot + 1], lengths, false));
        }
        Ok(())
    }

    pub(crate) fn quantization(self) -> Result<()> {
        let Self {
            b,
            step,
            args,
            shapes,
            types,
            values,
            specs,
            ..
        } = self;
        let out = step.results.start;
        let shape = &shapes[out];
        let axis = match step.params {
            OpParams::Quantize { axis } | OpParams::Dequantize { axis, .. } => axis
                .map(|i| crate::tensor::resolve_axis(i, shape.len()))
                .transpose()?,
            _ => return Err(invalid("expected quantization parameters")),
        };
        let precise = specs[step.inputs[0]].dtype == F64;
        let x = b.wide(args[0], shape);
        let ty = x.get_type(b.ctx);
        let dims = axis.into_iter().collect::<Vec<_>>();
        let (scale, zero, zero_dims) = if step.op == OpId::QuantizeDynamic {
            let axes = (0..shape.len())
                .filter(|&i| Some(i) != axis)
                .collect::<Vec<_>>();
            let t = types[out + 1];
            let z = b.splat(t, 0);
            let lo = b.reduce(x, shape, F64, &axes, OpId::Min)?;
            let hi = b.reduce(x, shape, F64, &axes, OpId::Max)?;
            let lo = emit!(b, MinimumOp, lo, z, t);
            let hi = emit!(b, MaximumOp, hi, z, t);
            let span = emit!(b, SubtractOp, hi, lo, t);
            let limit = b.number(t, F64, 255.);
            let normal = emit!(b, DivideOp, span, limit, t);
            let tiny = b.splat(t, 1);
            let normal = emit!(b, MaximumOp, normal, tiny, t);
            let high = emit!(b, DivideOp, hi, limit, t);
            let low = emit!(b, DivideOp, lo, limit, t);
            let alt = emit!(b, SubtractOp, high, low, t);
            let inf = b.number(t, F64, f64::INFINITY);
            let overflow = b.cmp(span, inf, F64, Dir::Eq)?;
            let scale = emit!(b, SelectOp, overflow, alt, normal, t);
            let one = b.number(t, F64, 1.);
            let empty = b.cmp(span, z, F64, Dir::Eq)?;
            let scale = emit!(b, SelectOp, empty, one, scale, t);
            let neg = emit!(b, NegateOp, lo, t);
            let q = emit!(b, DivideOp, neg, scale, t);
            let (scale, q) = if precise {
                // CPU may flush a tiny input (or scale) to zero. For these
                // groups calibrate in units of the least subnormal instead.
                let units = b.quant_units(x, shape)?;
                let low = b.reduce(units, shape, F64, &axes, OpId::Min)?;
                let high = b.reduce(units, shape, F64, &axes, OpId::Max)?;
                let low = emit!(b, MinimumOp, low, z, t);
                let high = emit!(b, MaximumOp, high, z, t);
                let span = emit!(b, SubtractOp, high, low, t);
                let span = emit!(b, DivideOp, span, limit, t);
                let small = b.number(t, F64, (1u64 << 52) as f64);
                let nonzero = b.cmp(span, z, F64, Dir::Gt)?;
                let tiny = b.cmp(span, small, F64, Dir::Lt)?;
                let tiny = emit!(b, AndOp, nonzero, tiny, tiny.get_type(b.ctx));
                let rounding = emit!(b, RoundNearestEvenOp, span, t);
                let mantissa = emit!(b, MaximumOp, rounding, one, t);
                let neg = emit!(b, NegateOp, low, t);
                let ratio = emit!(b, DivideOp, neg, mantissa, t);
                let int = tensor(b.ctx, &shapes[out + 1], element(I64));
                let raw = emit!(b, ConvertOp, mantissa, int);
                let sub = emit!(b, BitcastConvertOp, raw, t);
                (
                    emit!(b, SelectOp, tiny, sub, scale, t),
                    emit!(b, SelectOp, tiny, ratio, q, t),
                )
            } else {
                (scale, q)
            };
            let q = emit!(b, RoundNearestEvenOp, q, t);
            let zero = emit!(b, ConvertOp, q, types[out + 2]);
            values[out + 1] = Some(scale);
            values[out + 2] = Some(zero);
            (scale, b.wide(zero, &shapes[out + 2]), dims.clone())
        } else {
            let ss = &shapes[step.inputs[1]];
            let zs = &shapes[step.inputs[2]];
            let scale = b.wide(args[1], ss);
            let zero = b.wide(args[2], zs);
            let int = tensor(b.ctx, ss, element(I64));
            let raw = emit!(b, BitcastConvertOp, scale, int);
            let start = b.splat(int, 0);
            let end = b.splat(int, f64::INFINITY.to_bits());
            let neg = b.cmp(raw, start, I64, Dir::Le)?;
            let inf = b.cmp(raw, end, I64, Dir::Ge)?;
            let invalid = emit!(b, OrOp, neg, inf, neg.get_type(b.ctx));
            b.check(invalid, ss, RuntimeCheck::InvalidScale)?;
            b.valid_range(zero, zs, 0., 255., false, RuntimeCheck::InvalidZeroPoint)?;
            (
                scale,
                zero,
                if zs.is_empty() { vec![] } else { dims.clone() },
            )
        };
        let scale = emit!(b, BroadcastInDimOp, scale, ty, dims);
        let zero = emit!(b, BroadcastInDimOp, zero, ty, zero_dims);
        let y = if step.op == OpId::Dequantize {
            let v = emit!(b, SubtractOp, x, zero, ty);
            let normal = emit!(b, MultiplyOp, v, scale, ty);
            if specs[out].dtype == F64 && specs[step.inputs[1]].dtype == F64 {
                let min = b.number(ty, F64, f64::MIN_POSITIVE);
                let tiny = b.cmp(scale, min, F64, Dir::Lt)?;
                let units = b.quant_units(scale, shape)?;
                let prod = emit!(b, MultiplyOp, v, units, ty);
                let decoded = b.decode_quant_units(prod, shape)?;
                emit!(b, SelectOp, tiny, decoded, normal, ty)
            } else {
                normal
            }
        } else {
            b.valid_range(
                x,
                shape,
                f64::NEG_INFINITY,
                f64::INFINITY,
                true,
                RuntimeCheck::NonfiniteQuantization,
            )?;
            let v = emit!(b, DivideOp, x, scale, ty);
            let v = if precise
                && (step.op == OpId::QuantizeDynamic || specs[step.inputs[1]].dtype == F64)
            {
                let min = b.number(ty, F64, f64::MIN_POSITIVE * 256.);
                let tiny = b.cmp(scale, min, F64, Dir::Lt)?;
                let value = b.quant_units(x, shape)?;
                let denom = b.quant_units(scale, shape)?;
                let ratio = emit!(b, DivideOp, value, denom, ty);
                emit!(b, SelectOp, tiny, ratio, v, ty)
            } else {
                v
            };
            let v = emit!(b, RoundNearestEvenOp, v, ty);
            let v = emit!(b, AddOp, v, zero, ty);
            let lo = b.splat(ty, 0);
            let hi = b.number(ty, F64, 255.);
            let v = emit!(b, MaximumOp, v, lo, ty);
            emit!(b, MinimumOp, v, hi, ty)
        };
        values[out] = Some(emit!(b, ConvertOp, y, types[out]));
        Ok(())
    }
}

impl Lower<'_> {
    // Scale by 2^1074, reading subnormal mantissas as integers. Only
    // tiny calibration groups use the result, so large values may overflow.
    fn quant_units(&mut self, x: Value, shape: &[i64]) -> Result<Value> {
        let int = tensor(self.ctx, shape, element(I64));
        let t = x.get_type(self.ctx);
        let bits = emit!(self, BitcastConvertOp, x, int);
        let zero = self.splat(int, 0);
        let neg = self.cmp(bits, zero, I64, Dir::Lt)?;
        let mask = self.splat(int, i64::MAX as u64);
        let magnitude = emit!(self, AndOp, bits, mask, int);
        let min = self.splat(int, 1u64 << 52);
        let tiny = self.cmp(magnitude, min, I64, Dir::Lt)?;
        let units = emit!(self, ConvertOp, magnitude, t);
        let minus = emit!(self, NegateOp, units, t);
        let units = emit!(self, SelectOp, neg, minus, units, t);
        let k = self.number(t, F64, 2f64.powi(537));
        let normal = emit!(self, MultiplyOp, x, k, t);
        let normal = emit!(self, MultiplyOp, normal, k, t);
        Ok(emit!(self, SelectOp, tiny, units, normal, t))
    }

    fn decode_quant_units(&mut self, x: Value, shape: &[i64]) -> Result<Value> {
        let int = tensor(self.ctx, shape, element(I64));
        let t = x.get_type(self.ctx);
        let min = self.number(t, F64, (1u64 << 52) as f64);
        let mag = emit!(self, AbsOp, x, t);
        let tiny = self.cmp(mag, min, F64, Dir::Lt)?;
        let raw = emit!(self, ConvertOp, mag, int);
        let bits = emit!(self, BitcastConvertOp, x, int);
        let sign = self.splat(int, 1u64 << 63);
        let sign = emit!(self, AndOp, bits, sign, int);
        let raw = emit!(self, OrOp, raw, sign, int);
        let sub = emit!(self, BitcastConvertOp, raw, t);
        let k = self.number(t, F64, 2f64.powi(-537));
        let normal = emit!(self, MultiplyOp, x, k, t);
        let normal = emit!(self, MultiplyOp, normal, k, t);
        Ok(emit!(self, SelectOp, tiny, sub, normal, t))
    }

    fn valid_range(
        &mut self,
        x: Value,
        shape: &[i64],
        lo: f64,
        hi: f64,
        strict: bool,
        kind: RuntimeCheck,
    ) -> Result<()> {
        let t = x.get_type(self.ctx);
        let lo = self.number(t, F64, lo);
        let hi = self.number(t, F64, hi);
        let a = self.cmp(x, lo, F64, if strict { Dir::Gt } else { Dir::Ge })?;
        let c = self.cmp(x, hi, F64, if strict { Dir::Lt } else { Dir::Le })?;
        let p = a.get_type(self.ctx);
        let ok = emit!(self, AndOp, a, c, p);
        let bad = emit!(self, NotOp, ok, p);
        self.check(bad, shape, kind)
    }
}
