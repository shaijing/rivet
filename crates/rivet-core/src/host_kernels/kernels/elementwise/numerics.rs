//! CPU probability, activation and integer kernels.
use super::map::map_pair;
use super::map::map_single;
use crate::HostStorage;
use crate::host_kernels::HostElement;
use crate::host_kernels::kernels::float::FloatElement;
use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::tensor::ops::{Pair, Unary};
use crate::{DType, Error, LayoutRef, Result, StridedIndex};

host_kernels! { KERNELS;
    ALL => [
        Relu: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Relu, id.name())),
        Remainder: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::Remainder, id.name())),
        Fmod: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::Fmod, id.name())),
        FloorDivide: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::FloorDivide, id.name())),
        Powi: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::Powi, id.name())),
        RemainderScalar: Composite,
        FmodScalar: Composite,
        FloorDivideScalar: Composite,
    ],
    INTEGERS => [
        BitwiseAnd: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::BitwiseAnd, id.name())),
        BitwiseOr: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::BitwiseOr, id.name())),
        BitwiseXor: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::BitwiseXor, id.name())),
        BitwiseNot: Point(|[(x, l)], id|
            x.numeric_unary(l, Unary::BitwiseNot, id.name())),
        BitwiseLeftShift: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::BitwiseLeftShift, id.name())),
        BitwiseRightShift: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::BitwiseRightShift, id.name())),
        BitwiseAndScalar: Composite,
        BitwiseOrScalar: Composite,
        BitwiseXorScalar: Composite,
        BitwiseLeftShiftScalar: Composite,
        BitwiseRightShiftScalar: Composite,
    ],
    FLOATS => [
        Softmax: Axis(|[(x, l)], axis|
            Ok((x.softmax(l, axis, None, false)?, None))),
        LogSoftmax: Axis(|[(x, l)], axis|
            Ok((x.softmax(l, axis, None, true)?, None))),
        MaskedSoftmax: Axis(|[(x, l), (m, r)], axis|
            Ok((x.softmax(l, axis, Some((u8::host_storage_as_slice(m)?, r)), false)?, None))),
        Sigmoid: Point(|[(x, l)], id|
            x.numeric_unary(l, Unary::Sigmoid, id.name())),
        Sin: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Sin, id.name())),
        Cos: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Cos, id.name())),
        Tan: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Tan, id.name())),
        Asin: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Asin, id.name())),
        Acos: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Acos, id.name())),
        Atan: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Atan, id.name())),
        Atan2: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::Atan2, id.name())),
        Sinh: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Sinh, id.name())),
        Cosh: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Cosh, id.name())),
        Tanh: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Tanh, id.name())),
        Asinh: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Asinh, id.name())),
        Acosh: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Acosh, id.name())),
        Atanh: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Atanh, id.name())),
        Hypot: Point(|[(x, l), (y, r)], id|
            x.numeric_pair(l, y, r, Pair::Hypot, id.name())),
        Erf: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Erf, id.name())),
        Deg2Rad: Point(|[(x, l)], id|
            x.numeric_unary(l, Unary::Deg2Rad, id.name())),
        Rad2Deg: Point(|[(x, l)], id|
            x.numeric_unary(l, Unary::Rad2Deg, id.name())),
        Silu: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Silu, id.name())),
        Gelu: Point(|[(x, l)], id| x.numeric_unary(l, Unary::Gelu, id.name())),
        GeluErf: Point(|[(x, l)], id|
            x.numeric_unary(l, Unary::GeluErf, id.name())),
        LeakyRelu: Parameter(|(x, l), a, id|
            x.numeric_unary(l, Unary::LeakyRelu(a), id.name())),
        Softplus: Point(|[(x, l)], id|
            x.numeric_unary(l, Unary::Softplus, id.name())),
        Atan2Scalar: Composite,
        HypotScalar: Composite,
    ],
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

impl Unary {
    fn apply(self, x: f64) -> f64 {
        use Unary::*;
        match self {
            Sigmoid => sigmoid(x),
            Sin => x.sin(),
            Cos => x.cos(),
            Tan => x.tan(),
            Asin => x.asin(),
            Acos => x.acos(),
            Atan => x.atan(),
            Sinh => x.sinh(),
            Cosh => x.cosh(),
            Tanh => x.tanh(),
            Asinh => x.asinh(),
            Acosh => x.acosh(),
            Atanh => x.atanh(),
            Erf => libm::erf(x),
            Deg2Rad => x.to_radians(),
            Rad2Deg => x.to_degrees(),
            Relu => {
                if x < 0.0 {
                    0.0
                } else {
                    x
                }
            }
            LeakyRelu(slope) => {
                if x < 0.0 {
                    if slope == 0.0 { 0.0 } else { x * slope }
                } else {
                    x
                }
            }
            Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
            Silu | Gelu | GeluErf if x == f64::NEG_INFINITY => -0.0,
            Silu => x * sigmoid(x),
            Gelu => {
                0.5 * x
                    * (1.0
                        + (std::f64::consts::FRAC_2_PI.sqrt() * x * (1.0 + 0.044715 * x * x))
                            .tanh())
            }
            // erfc avoids cancellation of 1 + erf(x) in the negative tail.
            GeluErf => 0.5 * x * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2),
            BitwiseNot => unreachable!("integer-only operation"),
        }
    }
}

impl Pair {
    fn float(self, a: f64, b: f64) -> f64 {
        use Pair::*;
        match self {
            Atan2 => a.atan2(b),
            Hypot => a.hypot(b),
            Fmod => a % b,
            Remainder | FloorDivide => {
                // Derive both results from the truncating remainder to keep
                // near-multiple quotients consistent with the remainder.
                let r = a % b;
                let adjust = r != 0.0 && r.is_sign_negative() != b.is_sign_negative();
                if matches!(self, Remainder) {
                    if r == 0.0 {
                        0.0f64.copysign(b)
                    } else if adjust {
                        r + b
                    } else {
                        r
                    }
                } else if b == 0.0 {
                    a / b
                } else {
                    let q = (a - r) / b - f64::from(u8::from(adjust));
                    if q == 0.0 {
                        0.0f64.copysign(a / b)
                    } else {
                        q.round()
                    }
                }
            }
            _ => unreachable!("integer-only operation"),
        }
    }

    fn integer(self, a: i64, b: i64, dtype: DType, name: &'static str) -> Result<i64> {
        use Pair::*;
        Ok(match self {
            Fmod | Remainder | FloorDivide => {
                if b == 0 {
                    return Err(Error::DivisionByZero { dtype });
                }
                let r = a.wrapping_rem(b);
                let adjust = r != 0 && (r < 0) != (b < 0);
                match self {
                    Fmod => r,
                    Remainder => {
                        if adjust {
                            r + b
                        } else {
                            r
                        }
                    }
                    _ => a.wrapping_div(b) - i64::from(adjust),
                }
            }
            Powi => unreachable!("integer exponents have a separate dispatch"),
            BitwiseAnd => a & b,
            BitwiseOr => a | b,
            BitwiseXor => a ^ b,
            BitwiseLeftShift | BitwiseRightShift => {
                if !(0..(dtype.size_in_bytes() * 8) as i64).contains(&b) {
                    return Err(Error::InvalidIntegerOperand {
                        op: name,
                        value: b,
                        reason: "shift count must be nonnegative and less than the element width",
                    });
                }
                if matches!(self, BitwiseLeftShift) {
                    a << b
                } else {
                    a >> b
                }
            }
            Atan2 | Hypot => unreachable!("float-only operation"),
        })
    }
}

// Exponents stay in their integer dtype throughout broadcast traversal.
// Integer output uses exact modular products even above 2^53.
fn power_integer(a: i64, b: i64) -> Result<i64> {
    let mut exp = u64::try_from(b).map_err(|_| Error::InvalidIntegerOperand {
        op: "powi",
        value: b,
        reason: "integer bases require nonnegative exponents",
    })?;
    let mut base = a;
    let mut result = 1i64;
    while exp != 0 {
        if exp & 1 != 0 {
            result = result.wrapping_mul(base);
        }
        exp >>= 1;
        if exp != 0 {
            base = base.wrapping_mul(base);
        }
    }
    Ok(result)
}

fn power<E: Copy + Into<i64>>(
    bases: &HostStorage,
    layout: LayoutRef<'_>,
    exponents: &[E],
    rhs: LayoutRef<'_>,
) -> Result<HostStorage> {
    macro_rules! int {
        ($variant:ident, $x:expr) => {
            HostStorage::$variant(map_pair($x, layout, exponents, rhs, |a, b| {
                Ok(power_integer(i64::from(a), b.into())? as _)
            })?)
        };
    }
    fn float<T: FloatElement, E: Copy + Into<i64>>(
        bases: &[T],
        layout: LayoutRef<'_>,
        exponents: &[E],
        rhs: LayoutRef<'_>,
    ) -> Result<AlignedBuffer<T>> {
        map_pair(bases, layout, exponents, rhs, |a, b| {
            let b = b.into();
            let n = i32::try_from(b).map_err(|_| Error::InvalidIntegerOperand {
                op: "powi",
                value: b,
                reason: "floating bases require a signed 32-bit exponent",
            })?;
            let x = a.to_f64();
            let y = x.powi(n);
            // powi can overflow the positive power before taking its
            // reciprocal. Recover representable subnormals and leave room
            // for i32::MIN by removing one exponent before negating.
            let y = if n < 0 && y == 0.0 && x.is_finite() {
                let inv = x.recip();
                inv.powi(-(n + 1)) * inv
            } else {
                y
            };
            Ok(T::from_f64(y))
        })
    }
    Ok(match bases {
        HostStorage::U8(x) => int!(U8, x),
        HostStorage::U32(x) => int!(U32, x),
        HostStorage::I16(x) => int!(I16, x),
        HostStorage::I32(x) => int!(I32, x),
        HostStorage::I64(x) => int!(I64, x),
        HostStorage::F16(x) => HostStorage::F16(float(x, layout, exponents, rhs)?),
        HostStorage::BF16(x) => HostStorage::BF16(float(x, layout, exponents, rhs)?),
        HostStorage::F32(x) => HostStorage::F32(float(x, layout, exponents, rhs)?),
        HostStorage::F64(x) => HostStorage::F64(float(x, layout, exponents, rhs)?),
    })
}

trait NumericsOps: Sized {
    fn numeric_unary(&self, layout: LayoutRef<'_>, op: Unary, name: &'static str) -> Result<Self>;
    fn numeric_pair(
        &self,
        lhs_layout: LayoutRef<'_>,
        rhs: &Self,
        rhs_layout: LayoutRef<'_>,
        op: Pair,
        name: &'static str,
    ) -> Result<Self>;
    fn softmax(
        &self,
        layout: LayoutRef<'_>,
        dim: usize,
        mask: Option<(&[u8], LayoutRef<'_>)>,
        log: bool,
    ) -> Result<Self>;
}

impl NumericsOps for HostStorage {
    fn numeric_unary(&self, layout: LayoutRef<'_>, op: Unary, name: &'static str) -> Result<Self> {
        let unsupported = || Error::UnsupportedDTypeForOp {
            op: name,
            dtype: self.dtype(),
        };
        macro_rules! integer {
            ($variant:ident,$v:expr) => {{
                Self::$variant(match op {
                    Unary::BitwiseNot => map_single($v, layout, |x| Ok(!x))?,
                    Unary::Relu => map_single($v, layout, |x| Ok(x.max(0)))?,
                    _ => return Err(unsupported()),
                })
            }};
        }
        fn float<T: FloatElement>(
            values: &[T],
            layout: LayoutRef<'_>,
            op: Unary,
        ) -> Result<AlignedBuffer<T>> {
            map_single(values, layout, |x| Ok(T::from_f64(op.apply(x.to_f64()))))
        }
        Ok(match self {
            Self::U8(v) => integer!(U8, v),
            Self::U32(v) => integer!(U32, v),
            Self::I16(v) => integer!(I16, v),
            Self::I32(v) => integer!(I32, v),
            Self::I64(v) => integer!(I64, v),
            _ if matches!(op, Unary::BitwiseNot) => return Err(unsupported()),
            Self::F16(v) => Self::F16(float(v, layout, op)?),
            Self::BF16(v) => Self::BF16(float(v, layout, op)?),
            Self::F32(v) => Self::F32(float(v, layout, op)?),
            Self::F64(v) => Self::F64(float(v, layout, op)?),
        })
    }

    fn numeric_pair(
        &self,
        lhs_layout: LayoutRef<'_>,
        rhs: &Self,
        rhs_layout: LayoutRef<'_>,
        op: Pair,
        name: &'static str,
    ) -> Result<Self> {
        let dtype = self.dtype();
        if matches!(op, Pair::Powi) {
            return match rhs {
                Self::U8(v) => power(self, lhs_layout, v.as_slice(), rhs_layout),
                Self::U32(v) => power(self, lhs_layout, v.as_slice(), rhs_layout),
                Self::I16(v) => power(self, lhs_layout, v.as_slice(), rhs_layout),
                Self::I32(v) => power(self, lhs_layout, v.as_slice(), rhs_layout),
                Self::I64(v) => power(self, lhs_layout, v.as_slice(), rhs_layout),
                _ => Err(Error::UnsupportedDTypeForOp {
                    op: "powi exponent",
                    dtype: rhs.dtype(),
                }),
            };
        }
        let supported = match op {
            Pair::Atan2 | Pair::Hypot => dtype.is_float(),
            Pair::FloorDivide | Pair::Fmod | Pair::Remainder => true,
            _ => dtype.is_int(),
        };
        if !supported {
            return Err(Error::UnsupportedDTypeForOp { op: name, dtype });
        }
        macro_rules! integer {
            ($variant:ident,$x:expr,$y:expr) => {{
                Self::$variant(map_pair($x, lhs_layout, $y, rhs_layout, |a, b| {
                    Ok(op.integer(i64::from(a), i64::from(b), dtype, name)? as _)
                })?)
            }};
        }
        fn float<T: FloatElement>(
            lhs: &[T],
            lhs_layout: LayoutRef<'_>,
            rhs: &[T],
            rhs_layout: LayoutRef<'_>,
            op: Pair,
        ) -> Result<AlignedBuffer<T>> {
            map_pair(lhs, lhs_layout, rhs, rhs_layout, |x, y| {
                Ok(T::from_f64(op.float(x.to_f64(), y.to_f64())))
            })
        }
        Ok(match (self, rhs) {
            (Self::U8(x), Self::U8(y)) => integer!(U8, x, y),
            (Self::U32(x), Self::U32(y)) => integer!(U32, x, y),
            (Self::I16(x), Self::I16(y)) => integer!(I16, x, y),
            (Self::I32(x), Self::I32(y)) => integer!(I32, x, y),
            (Self::I64(x), Self::I64(y)) => integer!(I64, x, y),
            (Self::F16(x), Self::F16(y)) => Self::F16(float(x, lhs_layout, y, rhs_layout, op)?),
            (Self::BF16(x), Self::BF16(y)) => Self::BF16(float(x, lhs_layout, y, rhs_layout, op)?),
            (Self::F32(x), Self::F32(y)) => Self::F32(float(x, lhs_layout, y, rhs_layout, op)?),
            (Self::F64(x), Self::F64(y)) => Self::F64(float(x, lhs_layout, y, rhs_layout, op)?),
            _ => {
                return Err(Error::DTypeMismatch {
                    lhs: dtype,
                    rhs: rhs.dtype(),
                });
            }
        })
    }

    fn softmax(
        &self,
        layout: LayoutRef<'_>,
        dim: usize,
        mask: Option<(&[u8], LayoutRef<'_>)>,
        log: bool,
    ) -> Result<Self> {
        Ok(match self {
            Self::F16(v) => Self::F16(normalize(v, layout, dim, mask, log)?),
            Self::BF16(v) => Self::BF16(normalize(v, layout, dim, mask, log)?),
            Self::F32(v) => Self::F32(normalize(v, layout, dim, mask, log)?),
            Self::F64(v) => Self::F64(normalize(v, layout, dim, mask, log)?),
            _ => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: if log {
                        "log_softmax"
                    } else if mask.is_some() {
                        "masked_softmax"
                    } else {
                        "softmax"
                    },
                    dtype: self.dtype(),
                });
            }
        })
    }
}

fn normalize<T: FloatElement>(
    values: &[T],
    layout: LayoutRef<'_>,
    dim: usize,
    mask: Option<(&[u8], LayoutRef<'_>)>,
    log: bool,
) -> Result<AlignedBuffer<T>> {
    if dim >= layout.dims().len() {
        return Err(Error::InvalidDim {
            dim,
            rank: layout.dims().len(),
        });
    }
    if let Some((_, mask_layout)) = mask
        && mask_layout.dims() != layout.dims()
    {
        return Err(Error::ShapeMismatchBinary {
            lhs: layout.dims().to_vec(),
            rhs: mask_layout.dims().to_vec(),
        });
    }
    let values = ValidatedValues::new(values, layout)?;
    let mask = mask
        .map(|(data, layout)| ValidatedValues::new(data, layout).map(|v| (v, layout)))
        .transpose()?;
    let count = layout.checked_elem_count()?;
    let mut output = AlignedBufferBuilder::new(count)?;
    if count == 0 {
        return output.finish().map_err(Into::into);
    }
    // Each output lane is one column of an axis_len x inner contiguous block.
    let mut dims = layout.dims().to_vec();
    let width = dims.remove(dim);
    let inner = dims[dim..].iter().product::<usize>();
    let mut strides = layout.stride().to_vec();
    let step = strides.remove(dim);
    let lanes = StridedIndex::new(&dims, &strides, layout.start_offset());
    let mut mask_strides = mask
        .as_ref()
        .map(|(_, l)| l.stride().to_vec())
        .unwrap_or_default();
    let mask_step = if mask.is_some() {
        mask_strides.remove(dim)
    } else {
        0
    };
    let mut mask_lanes = mask
        .as_ref()
        .map(|(_, l)| StridedIndex::new(&dims, &mask_strides, l.start_offset()));
    // SAFETY: source and mask layouts were validated and have identical
    // dimensions. Each lane writes exactly width slots. The quotient and
    // remainder of lane/inner uniquely select the output block and column.
    unsafe {
        output.try_initialize(|dst| {
            for (lane, start) in lanes.enumerate() {
                let mask_start = mask_lanes.as_mut().and_then(Iterator::next).unwrap_or(0);
                let enabled = |i: usize| {
                    mask.as_ref()
                        .is_none_or(|(v, _)| v.read(mask_start + i * mask_step) != 0)
                };
                let read = |i: usize| values.read(start + i * step).to_f64();
                let mut max = f64::NEG_INFINITY;
                let mut active = 0usize;
                let mut inf_count = 0usize;
                for i in 0..width {
                    if !enabled(i) {
                        continue;
                    }
                    let x = read(i);
                    active += 1;
                    if x.is_nan() {
                        max = x;
                        break;
                    }
                    if x == f64::INFINITY {
                        inf_count += 1;
                    }
                    max = max.max(x);
                }
                let total = if max.is_finite() {
                    (0..width)
                        .filter(|&i| enabled(i))
                        .map(|i| (read(i) - max).exp())
                        .sum::<f64>()
                } else if max == f64::INFINITY {
                    inf_count as f64
                } else {
                    active as f64
                };
                let log_total = if log { total.ln() } else { 0.0 };
                let base = (lane / inner) * width * inner + lane % inner;
                for i in 0..width {
                    let y = if !enabled(i) {
                        0.0
                    } else if max.is_nan() {
                        f64::NAN
                    } else {
                        let x = read(i);
                        // Equal infinite maxima share probability mass. Every
                        // other value in a lane with +inf has zero probability.
                        let delta = if x == max { 0.0 } else { x - max };
                        if log {
                            delta - log_total
                        } else {
                            delta.exp() / total
                        }
                    };
                    dst.add(base + i * inner).write(T::from_f64(y));
                }
            }
            true
        });
    }
    output.finish().map_err(Into::into)
}
