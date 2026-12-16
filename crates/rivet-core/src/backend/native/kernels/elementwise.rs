//! Dtype dispatch for unary math. Half formats use f32 and round once on store.
use super::CpuStorage;
use super::utils::map_single;
use crate::OpParams;
use crate::{DType, Error, Layout, Result};
use half::{bf16, f16};

// This selector is internal to the CPU arithmetic loop.
macro_rules! unary_math {
    ($($op:ident),+) => {
        #[derive(Clone, Copy)]
        enum ElementwiseOp { $($op,)+ RoundTo(i32) }

        impl ElementwiseOp {
            fn name(self) -> &'static str {
                match self {
                    $(Self::$op => crate::OpId::$op.name(),)+
                    Self::RoundTo(_) => crate::OpId::RoundTo.name(),
                }
            }
        }
    };
}
unary_math!(
    Exp, Log, Log1p, Expm1, Sqrt, Recip, Rsqrt, Floor, Ceil, Trunc, Sign
);

cpu_kernels! { KERNELS;
    FLOATS => [
        Exp: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Exp)),
        Log: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Log)),
        Log1p: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Log1p)),
        Expm1: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Expm1)),
        Sqrt: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Sqrt)),
        Recip: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Recip)),
        Rsqrt: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Rsqrt)),
        Pow: Point(|[(x, l), (y, r)], OpParams::None| x.pow(l, y, r)),
        Powf: Point(|[(x, l)], OpParams::Exponent(e)| x.powf(l, *e)),
        Elu: Point(|[(x, l)], OpParams::Alpha(a)| x.elu(l, *a)),
        BroadcastPow: Composite,
    ],
    ALL => [
        Floor: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Floor)),
        Ceil: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Ceil)),
        RoundTo: Point(|[(x, l)], OpParams::Decimals(n)|
            x.elementwise(l, ElementwiseOp::RoundTo(*n))),
        Trunc: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Trunc)),
        Sign: Point(|[(x, l)], OpParams::None| x.elementwise(l, ElementwiseOp::Sign)),
        Affine: Point(|[(x, l)], OpParams::Affine { mul, add }| x.affine(l, *mul, *add)),
        Clamp: Composite,
        ClampMin: Composite,
        ClampMax: Composite,
        Square: Composite,
        Round: Composite,
        BroadcastAdd: Composite,
        BroadcastSub: Composite,
        BroadcastMul: Composite,
        BroadcastDiv: Composite,
        BroadcastMinimum: Composite,
        BroadcastMaximum: Composite,
    ],
}

fn round_integer(value: i128, scale: i128) -> i128 {
    let quotient = value / scale;
    let twice = 2 * (value % scale).abs();
    let adjust = twice > scale || (twice == scale && quotient % 2 != 0);
    (quotient + if adjust { value.signum() } else { 0 }) * scale
}

impl CpuStorage {
    fn elementwise(&self, layout: &Layout, op: ElementwiseOp) -> Result<Self> {
        use ElementwiseOp::*;
        // Every supported integer fits in 19 decimal digits. A coarser
        // rounding unit than 10^19 always produces zero.
        macro_rules! integer {
            ($variant:ident, $v:expr, $ty:ty) => {{
                let data = match op {
                    Sign => map_single($v, layout, |x| Ok(i128::from(x).signum() as $ty))?,
                    RoundTo(d) if d < 0 => {
                        let scale = 10i128.pow(d.unsigned_abs().min(20));
                        map_single($v, layout, |x| {
                            <$ty>::try_from(round_integer(i128::from(x), scale)).map_err(|_| {
                                Error::RoundingOverflow {
                                    dtype: DType::$variant,
                                }
                            })
                        })?
                    }
                    Floor | Ceil | Trunc | RoundTo(_) => return self.copy_logical(layout),
                    _ => {
                        return Err(Error::UnsupportedDTypeForOp {
                            op: op.name(),
                            dtype: self.dtype(),
                        });
                    }
                };
                Self::$variant(data)
            }};
        }
        macro_rules! float {
            ($variant:ident, $v:expr, $ty:ty, $load:expr, $store:expr) => {{
                let scale = if let RoundTo(d) = op {
                    if d.unsigned_abs() > <$ty>::MAX_10_EXP as u32 {
                        return Err(Error::InvalidDecimals {
                            decimals: d,
                            dtype: DType::$variant,
                        });
                    }
                    (10.0 as $ty).powi(d.abs())
                } else {
                    1.0
                };
                Self::$variant(map_single($v, layout, |value| {
                    let x: $ty = $load(value);
                    let y = match op {
                        Exp => x.exp(),
                        Log => x.ln(),
                        Log1p => x.ln_1p(),
                        Expm1 => x.exp_m1(),
                        Sqrt => x.sqrt(),
                        Recip => x.recip(),
                        Rsqrt => x.sqrt().recip(),
                        Floor => x.floor(),
                        Ceil => x.ceil(),
                        Trunc => x.trunc(),
                        Sign if x == 0.0 || x.is_nan() => x,
                        Sign => x.signum(),
                        RoundTo(0) => x.round_ties_even(),
                        RoundTo(d) if d < 0 => (x / scale).round_ties_even() * scale,
                        RoundTo(_) => {
                            let scaled = x * scale;
                            if scaled.is_finite() {
                                scaled.round_ties_even() / scale
                            } else {
                                x
                            }
                        }
                    };
                    Ok($store(y))
                })?)
            }};
        }
        Ok(match self {
            Self::U8(v) => integer!(U8, v, u8),
            Self::U32(v) => integer!(U32, v, u32),
            Self::I16(v) => integer!(I16, v, i16),
            Self::I32(v) => integer!(I32, v, i32),
            Self::I64(v) => integer!(I64, v, i64),
            Self::F16(v) => float!(F16, v, f32, f16::to_f32, f16::from_f32),
            Self::BF16(v) => float!(BF16, v, f32, bf16::to_f32, bf16::from_f32),
            Self::F32(v) => float!(F32, v, f32, f32::from, f32::from),
            Self::F64(v) => float!(F64, v, f64, f64::from, f64::from),
        })
    }
}
