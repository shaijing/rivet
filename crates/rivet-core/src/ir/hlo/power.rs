//! Integer exponents. Preserve exponent bits even for low precision bases.

use rivet_pjrt::RuntimeCheck;

use crate::ir::hlo::*;

pub(super) fn check_kind(base: DType, exp: DType) -> Option<RuntimeCheck> {
    use crate::DType::*;
    if base.is_int() {
        matches!(exp, I16 | I32 | I64).then_some(RuntimeCheck::NegativeExponent)
    } else {
        matches!(exp, U32 | I64).then_some(RuntimeCheck::ExponentOutOfRange)
    }
}

impl Lower<'_> {
    pub(super) fn powi(
        &mut self,
        x: Value,
        y: Value,
        d: DType,
        e: DType,
        shape: &[i64],
    ) -> Result<Value> {
        let ty = x.get_type(self.ctx);
        if let Some(kind) = check_kind(d, e) {
            let v = self.i64_value(y, shape);
            let t = v.get_type(self.ctx);
            let bad = if d.is_int() {
                let zero = self.splat(t, 0);
                self.cmp(v, zero, DType::I64, Dir::Lt)?
            } else {
                let min = self.splat(t, i32::MIN as u64);
                let max = self.splat(t, i32::MAX as u64);
                let low = self.cmp(v, min, DType::I64, Dir::Lt)?;
                let high = self.cmp(v, max, DType::I64, Dir::Gt)?;
                emit!(self, OrOp, low, high, low.get_type(self.ctx))
            };
            self.check(bad, shape, kind)?;
        }
        if d.is_float() {
            return self.float_powi(x, y, d, e, shape);
        }
        // Square and multiply in the base dtype. Odd bases can still depend
        // on high exponent bits after many wrapping multiplications.
        let et = y.get_type(self.ctx);
        let mut base = x;
        let mut product = self.splat(ty, 1);
        let bits =
            e.size_in_bytes() * 8 - usize::from(matches!(e, DType::I16 | DType::I32 | DType::I64));
        for bit in 0..bits {
            let mask = self.splat(et, 1u64 << bit);
            let active = emit!(self, AndOp, y, mask, et);
            let set = self.cmp(active, mask, e, Dir::Eq)?;
            let next = emit!(self, MultiplyOp, product, base, ty);
            product = emit!(self, SelectOp, set, next, product, ty);
            if bit + 1 < bits {
                base = emit!(self, MultiplyOp, base, base, ty);
            }
        }
        Ok(product)
    }

    fn float_powi(
        &mut self,
        x: Value,
        y: Value,
        d: DType,
        e: DType,
        shape: &[i64],
    ) -> Result<Value> {
        // Every valid exponent is exactly representable in f64. Taking the
        // magnitude first also avoids pow implementations losing the parity
        // of a large odd exponent on a negative base.
        let out = x.get_type(self.ctx);
        let a = self.wide(x, shape);
        let ft = a.get_type(self.ctx);
        let exp = emit!(self, ConvertOp, y, ft);
        let mag = emit!(self, AbsOp, a, ft);
        let power = emit!(self, PowerOp, mag, exp, ft);
        let (storage, min, shift) = match d {
            DType::F64 => (ElementType::I64, f64::MIN_POSITIVE, 1074),
            DType::F32 => (ElementType::I32, f32::MIN_POSITIVE as f64, 149),
            DType::F16 => (ElementType::I16, f16::MIN_POSITIVE.to_f64(), 24),
            DType::BF16 => (ElementType::I16, bf16::MIN_POSITIVE.to_f64(), 133),
            _ => unreachable!(),
        };
        // XLA CPU workers may flush underflow to zero. Form subnormal
        // mantissas as integers, measuring the result in units of the
        // smallest representable value. For f64 scale before squaring.
        let bits = tensor(self.ctx, shape, storage);
        let tiny = self.number(ft, DType::F64, min);
        let small = self.cmp(power, tiny, DType::F64, Dir::Lt)?;
        let et = y.get_type(self.ctx);
        let one = self.splat(et, 1);
        let low = emit!(self, AndOp, y, one, et);
        let odd = self.cmp(low, one, e, Dir::Eq)?;
        let units = if d == DType::F64 {
            // Split n = 2*k + r using integer division. A fractional
            // exponent would introduce a rounded square root at ties
            // such as 2^-1075, which must round to even (zero).
            let two = self.splat(et, 2);
            let k = emit!(self, DivideOp, y, two, et);
            let k = emit!(self, ConvertOp, k, ft);
            let root = emit!(self, PowerOp, mag, k, ft);
            let scale = self.number(ft, d, 2f64.powi(shift / 2));
            let scaled = emit!(self, MultiplyOp, root, scale, ft);
            let zero = self.splat(ft, 0);
            let neg = self.cmp(exp, zero, d, Dir::Lt)?;
            let mul = emit!(self, MultiplyOp, scaled, mag, ft);
            let div = emit!(self, DivideOp, scaled, mag, ft);
            let tail = emit!(self, SelectOp, neg, div, mul, ft);
            let adjusted = emit!(self, SelectOp, odd, tail, scaled, ft);
            emit!(self, MultiplyOp, scaled, adjusted, ft)
        } else {
            let scale = self.number(ft, DType::F64, 2f64.powi(shift));
            emit!(self, MultiplyOp, power, scale, ft)
        };
        let rounded = emit!(self, RoundNearestEvenOp, units, ft);
        let subnormal = emit!(self, ConvertOp, rounded, bits);
        let value = emit!(self, ConvertOp, power, out);
        let normal = emit!(self, BitcastConvertOp, value, bits);
        let raw = emit!(self, SelectOp, small, subnormal, normal, bits);
        let source = emit!(self, BitcastConvertOp, x, bits);
        let top = self.splat(bits, 1u64 << (d.size_in_bytes() * 8 - 1));
        let sign = emit!(self, AndOp, source, top, bits);
        let negative = emit!(self, OrOp, raw, sign, bits);
        let signed = emit!(self, SelectOp, odd, negative, raw, bits);
        let identity = self.cmp(y, one, e, Dir::Eq)?;
        let result = emit!(self, SelectOp, identity, source, signed, bits);
        Ok(emit!(self, BitcastConvertOp, result, out))
    }
}
