//! Elementwise lowerings. Keep predicates as i1 inside StableHLO and expose
//! Rivet masks as u8 at tensor boundaries.
use super::*;

impl Lower<'_> {
    pub(super) fn cmp(&mut self, a: Value, b: Value, d: DType, direction: Dir) -> Result<Value> {
        let kind = match d {
            DType::U8 | DType::U32 => ComparisonKind::Unsigned,
            _ if d.is_int() => ComparisonKind::Signed,
            _ => ComparisonKind::Float,
        };
        let op = CompareOp::new_inferred(self.ctx, a, b, direction, Some(kind))
            .map_err(|e| Error::Ir(format!("compare: {e}")))?;
        Ok(self.push(op))
    }

    pub(super) fn mask(&mut self, x: Value, input: &[i64], out: &[i64]) -> Result<Value> {
        let x = self.broadcast(x, input, out, DType::U8)?;
        let zero = self.splat(x.get_type(self.ctx), 0);
        self.cmp(x, zero, DType::U8, Dir::Ne)
    }

    pub(super) fn binary(
        &mut self,
        op: OpId,
        x: Value,
        y: Value,
        d: DType,
        ty: TypeHandle,
    ) -> Result<Value> {
        use OpId::*;
        Ok(match op {
            BitwiseAnd | BitwiseAndScalar => emit!(self, AndOp, x, y, ty),
            BitwiseOr | BitwiseOrScalar => emit!(self, OrOp, x, y, ty),
            BitwiseXor | BitwiseXorScalar => emit!(self, XorOp, x, y, ty),
            BitwiseLeftShift | BitwiseLeftShiftScalar => emit!(self, ShiftLeftOp, x, y, ty),
            BitwiseRightShift | BitwiseRightShiftScalar if matches!(d, DType::U8 | DType::U32) => {
                emit!(self, ShiftRightLogicalOp, x, y, ty)
            }
            BitwiseRightShift | BitwiseRightShiftScalar => {
                emit!(self, ShiftRightArithmeticOp, x, y, ty)
            }
            Powi if d.is_float() => {
                let exponent = emit!(self, ConvertOp, y, ty);
                let power = emit!(self, PowerOp, x, exponent, ty);
                // An odd integer can round to an even floating point exponent.
                let one = self.splat(y.get_type(self.ctx), 1);
                let low = emit!(self, AndOp, y, one, y.get_type(self.ctx));
                let odd = self.cmp(low, one, DType::I32, Dir::Eq)?;
                let zero = self.splat(ty, 0);
                let negative = self.cmp(x, zero, d, Dir::Lt)?;
                let signed = emit!(self, AndOp, odd, negative, odd.get_type(self.ctx));
                let magnitude = emit!(self, AbsOp, power, ty);
                let negated = emit!(self, NegateOp, magnitude, ty);
                emit!(self, SelectOp, signed, negated, power, ty)
            }
            Hypot | HypotScalar if d.is_float() => {
                let a = emit!(self, AbsOp, x, ty);
                let b = emit!(self, AbsOp, y, ty);
                let hi = emit!(self, MaximumOp, a, b, ty);
                let lo = emit!(self, MinimumOp, a, b, ty);
                let ratio = emit!(self, DivideOp, lo, hi, ty);
                let sq = emit!(self, MultiplyOp, ratio, ratio, ty);
                let one = self.number(ty, d, 1.);
                let total = emit!(self, AddOp, one, sq, ty);
                let root = emit!(self, SqrtOp, total, ty);
                let value = emit!(self, MultiplyOp, hi, root, ty);
                let zero = self.splat(ty, 0);
                let is_zero = self.cmp(hi, zero, d, Dir::Eq)?;
                let value = emit!(self, SelectOp, is_zero, zero, value, ty);
                let inf = self.number(ty, d, f64::INFINITY);
                let ai = self.cmp(a, inf, d, Dir::Eq)?;
                let bi = self.cmp(b, inf, d, Dir::Eq)?;
                let infinite = emit!(self, OrOp, ai, bi, ai.get_type(self.ctx));
                emit!(self, SelectOp, infinite, inf, value, ty)
            }
            Fmod | FmodScalar if d.is_float() => emit!(self, RemainderOp, x, y, ty),
            Remainder | RemainderScalar | FloorDivide | FloorDivideScalar if d.is_float() => {
                let r = emit!(self, RemainderOp, x, y, ty);
                let zero = self.splat(ty, 0);
                let nz = self.cmp(r, zero, d, Dir::Ne)?;
                let pred = nz.get_type(self.ctx);
                let rn = self.cmp(r, zero, d, Dir::Lt)?;
                let yn = self.cmp(y, zero, d, Dir::Lt)?;
                let diff = emit!(self, XorOp, rn, yn, pred);
                let adjust = emit!(self, AndOp, diff, nz, pred);
                let neg_zero = self.number(ty, d, -0.);
                if matches!(op, Remainder | RemainderScalar) {
                    let sum = emit!(self, AddOp, r, y, ty);
                    let result = emit!(self, SelectOp, adjust, sum, r, ty);
                    let signed = emit!(self, SelectOp, yn, neg_zero, zero, ty);
                    emit!(self, SelectOp, nz, result, signed, ty)
                } else {
                    let exact = emit!(self, SubtractOp, x, r, ty);
                    let q = emit!(self, DivideOp, exact, y, ty);
                    let adj = emit!(self, ConvertOp, adjust, ty);
                    let q = emit!(self, SubtractOp, q, adj, ty);
                    let q = emit!(self, RoundNearestAfzOp, q, ty);
                    let div = emit!(self, DivideOp, x, y, ty);
                    let signed = emit!(self, MultiplyOp, div, zero, ty);
                    let q_zero = self.cmp(q, zero, d, Dir::Eq)?;
                    let result = emit!(self, SelectOp, q_zero, signed, q, ty);
                    let div_zero = self.cmp(y, zero, d, Dir::Eq)?;
                    emit!(self, SelectOp, div_zero, div, result, ty)
                }
            }
            _ => {
                let direction = match op {
                    Eq | EqScalar => Dir::Eq,
                    Ne | NeScalar => Dir::Ne,
                    Lt | LtScalar => Dir::Lt,
                    Le | LeScalar => Dir::Le,
                    Gt | GtScalar => Dir::Gt,
                    Ge | GeScalar => Dir::Ge,
                    _ => return Err(Error::Ir(format!("unsupported rivet.{op} for {d:?}"))),
                };
                let pred = self.cmp(x, y, d, direction)?;
                emit!(self, ConvertOp, pred, ty)
            }
        })
    }

    pub(super) fn math(&mut self, s: &Step, x: Value, d: DType, ty: TypeHandle) -> Result<Value> {
        use OpId::*;
        use std::f64::consts::LN_2;
        let zero = self.splat(ty, 0);
        let one = self.number(ty, d, 1.);
        Ok(match s.op {
            Round => emit!(self, RoundNearestEvenOp, x, ty),
            Sign => emit!(self, SignOp, x, ty),
            Trunc => {
                let neg = self.cmp(x, zero, d, Dir::Lt)?;
                let up = emit!(self, CeilOp, x, ty);
                let down = emit!(self, FloorOp, x, ty);
                emit!(self, SelectOp, neg, up, down, ty)
            }
            Elu | LeakyRelu => {
                let OpParams::Scalar(OpScalar::F64(alpha)) = s.params else {
                    return Err(invalid("expected activation coefficient"));
                };
                let negative = self.cmp(x, zero, d, Dir::Lt)?;
                let a = self.number(ty, d, alpha);
                let v = if s.op == Elu {
                    emit!(self, ExponentialMinusOneOp, x, ty)
                } else {
                    x
                };
                let v = if alpha == 0. {
                    zero
                } else {
                    emit!(self, MultiplyOp, a, v, ty)
                };
                emit!(self, SelectOp, negative, v, x, ty)
            }
            Softplus => {
                let abs = emit!(self, AbsOp, x, ty);
                let neg = emit!(self, NegateOp, abs, ty);
                let exp = emit!(self, ExponentialOp, neg, ty);
                let log = emit!(self, LogPlusOneOp, exp, ty);
                let pos = emit!(self, MaximumOp, x, zero, ty);
                emit!(self, AddOp, pos, log, ty)
            }
            Deg2Rad | Rad2Deg => {
                let k = self.number(
                    ty,
                    d,
                    if s.op == Deg2Rad {
                        1f64.to_radians()
                    } else {
                        1f64.to_degrees()
                    },
                );
                emit!(self, MultiplyOp, x, k, ty)
            }
            Atan => emit!(self, Atan2Op, x, one, ty),
            Asin | Acos => {
                let a = emit!(self, SubtractOp, one, x, ty);
                let b = emit!(self, AddOp, one, x, ty);
                let product = emit!(self, MultiplyOp, a, b, ty);
                let root = emit!(self, SqrtOp, product, ty);
                if s.op == Asin {
                    emit!(self, Atan2Op, x, root, ty)
                } else {
                    emit!(self, Atan2Op, root, x, ty)
                }
            }
            Sinh | Cosh => {
                let a = emit!(self, AbsOp, x, ty);
                let ln2 = self.number(ty, d, LN_2);
                let half_exp = emit!(self, SubtractOp, a, ln2, ty);
                let half_exp = emit!(self, ExponentialOp, half_exp, ty);
                let twice = emit!(self, AddOp, a, a, ty);
                let neg = emit!(self, NegateOp, twice, ty);
                if s.op == Sinh {
                    let em1 = emit!(self, ExponentialMinusOneOp, neg, ty);
                    let sign = emit!(self, SignOp, x, ty);
                    let scale = emit!(self, NegateOp, em1, ty);
                    let abs = emit!(self, MultiplyOp, half_exp, scale, ty);
                    emit!(self, MultiplyOp, sign, abs, ty)
                } else {
                    let exp = emit!(self, ExponentialOp, neg, ty);
                    let scale = emit!(self, AddOp, one, exp, ty);
                    emit!(self, MultiplyOp, half_exp, scale, ty)
                }
            }
            Atanh => {
                let l = emit!(self, LogPlusOneOp, x, ty);
                let neg = emit!(self, NegateOp, x, ty);
                let r = emit!(self, LogPlusOneOp, neg, ty);
                let diff = emit!(self, SubtractOp, l, r, ty);
                let half = self.number(ty, d, 0.5);
                emit!(self, MultiplyOp, half, diff, ty)
            }
            Asinh | Acosh => {
                let a = if s.op == Asinh {
                    emit!(self, AbsOp, x, ty)
                } else {
                    x
                };
                let sq = emit!(self, MultiplyOp, a, a, ty);
                let arg = if s.op == Asinh {
                    let plus = emit!(self, AddOp, sq, one, ty);
                    let root = emit!(self, SqrtOp, plus, ty);
                    let den = emit!(self, AddOp, root, one, ty);
                    let quot = emit!(self, DivideOp, sq, den, ty);
                    emit!(self, AddOp, a, quot, ty)
                } else {
                    let sub = emit!(self, SubtractOp, a, one, ty);
                    let add = emit!(self, AddOp, a, one, ty);
                    let product = emit!(self, MultiplyOp, sub, add, ty);
                    let root = emit!(self, SqrtOp, product, ty);
                    emit!(self, AddOp, sub, root, ty)
                };
                let v = emit!(self, LogPlusOneOp, arg, ty);
                let log = emit!(self, LogOp, a, ty);
                let ln2 = self.number(ty, d, LN_2);
                let large = emit!(self, AddOp, log, ln2, ty);
                let inf = self.number(ty, d, f64::INFINITY);
                let overflow = self.cmp(sq, inf, d, Dir::Eq)?;
                let v = emit!(self, SelectOp, overflow, large, v, ty);
                if s.op == Asinh {
                    let sign = emit!(self, SignOp, x, ty);
                    emit!(self, MultiplyOp, sign, v, ty)
                } else {
                    v
                }
            }
            Erf | GeluErf => self.erf(x, d, ty, s.op == GeluErf)?,
            _ => return Err(invalid("unknown mathematical primitive")),
        })
    }

    // Approximate the scaled complement so the negative GELU tail does
    // not lose precision to cancellation in 1 + erf(x / sqrt(2)).
    fn erf(&mut self, x: Value, d: DType, ty: TypeHandle, gelu: bool) -> Result<Value> {
        let abs = emit!(self, AbsOp, x, ty);
        let a = if gelu {
            let k = self.number(ty, d, std::f64::consts::FRAC_1_SQRT_2);
            emit!(self, MultiplyOp, abs, k, ty)
        } else {
            abs
        };
        // exp(-28^2) rounds to zero even in f64. Bound the argument
        // before mapping [0, infinity] into [-1, 1].
        let bound = self.number(ty, d, 28.);
        let a = emit!(self, MinimumOp, a, bound, ty);
        let one = self.number(ty, d, 1.);
        let two = self.number(ty, d, 2.);
        let den = emit!(self, AddOp, a, two, ty);
        let u = emit!(self, DivideOp, a, den, ty);
        let twice = emit!(self, AddOp, u, u, ty);
        let t = emit!(self, SubtractOp, twice, one, ty);
        let coeffs = if d == DType::F64 { ERFCX64 } else { ERFCX32 };
        let mut p = self.number(ty, d, coeffs[0]);
        for &coefficient in &coeffs[1..] {
            let k = self.number(ty, d, coefficient);
            let product = emit!(self, MultiplyOp, t, p, ty);
            p = emit!(self, AddOp, product, k, ty);
        }
        let delta = emit!(self, MultiplyOp, u, p, ty);
        let scaled = emit!(self, SubtractOp, one, delta, ty);
        let sq = emit!(self, MultiplyOp, a, a, ty);
        let arg = emit!(self, NegateOp, sq, ty);
        if gelu {
            let exp = emit!(self, ExponentialOp, arg, ty);
            let tail = emit!(self, MultiplyOp, exp, scaled, ty);
            let positive = emit!(self, SubtractOp, two, tail, ty);
            let zero = self.splat(ty, 0);
            let neg = self.cmp(x, zero, d, Dir::Lt)?;
            let factor = emit!(self, SelectOp, neg, tail, positive, ty);
            let half = self.number(ty, d, 0.5);
            let h = emit!(self, MultiplyOp, half, x, ty);
            let value = emit!(self, MultiplyOp, h, factor, ty);
            let empty = self.cmp(factor, zero, d, Dir::Eq)?;
            let neg_zero = self.number(ty, d, -0.);
            Ok(emit!(self, SelectOp, empty, neg_zero, value, ty))
        } else {
            let em1 = emit!(self, ExponentialMinusOneOp, arg, ty);
            let correction = emit!(self, MultiplyOp, em1, scaled, ty);
            let v = emit!(self, SubtractOp, delta, correction, ty);
            let sign = emit!(self, SignOp, x, ty);
            Ok(emit!(self, MultiplyOp, sign, v, ty))
        }
    }
}

// Chebyshev interpolation of (1 - exp(a*a)*erfc(a)) / u, where
// u = a/(a+2) and t = 2*u-1. Generated with 64 decimal digits via
// mpmath.chebyfit on [-1,1], substituting a = 2*(1+t)/(1-t).
const ERFCX64: &[f64] = &[
    4.157125214922606e-10,
    3.955258086505844e-10,
    -3.35727390429132e-09,
    -4.785942882103314e-09,
    9.794696100581344e-09,
    2.4476805126863068e-08,
    1.1705918613687643e-09,
    -5.8485131672245286e-08,
    -1.0130921918706415e-07,
    -2.1605308396695625e-08,
    3.074639174401206e-07,
    6.921770703096656e-07,
    1.292567339134428e-07,
    -2.5138487958521364e-06,
    -4.9839838392386596e-06,
    2.1963325147647975e-06,
    2.572622765662621e-05,
    2.9434691902579145e-05,
    -8.448433558361954e-05,
    -0.0002642381334394891,
    0.00017712685139405844,
    0.0017868272092282597,
    -9.254070455443619e-05,
    -0.013902382774043926,
    0.006436597965327015,
    0.15152056406613942,
    -0.6348369525510718,
    1.4892086473789885,
];
const ERFCX32: &[f64] = &[
    1.3087962083140265e-05,
    2.702257821557992e-05,
    -7.129389913263245e-05,
    -0.00025905420730391854,
    0.00017055513876908715,
    0.0017836392906560323,
    -9.103428808689478e-05,
    -0.01390158091072123,
    0.006436470262224446,
    0.1515204931981316,
    -0.6348369507812336,
    1.489208648368954,
];
