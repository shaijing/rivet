//! CubeCL specializes each launch for a single operation and storage type.
use super::{CudaDevice, CudaRuntime, CudaStorage};
use crate::tensor::ops::typed::{self, Kernel, KernelSpec};
use crate::{DType, OpId, Result, Shape, Tensor};
use cubecl::prelude::*;
use half::{bf16, f16};

#[cube(launch)]
fn unary<T: Numeric, F: Float<WithScalar<bool> = bool>>(
    src: &Array<T>,
    dst: &mut Array<T>,
    #[comptime] op: OpId,
) {
    let i = ABSOLUTE_POS;
    if i < dst.len() {
        let x = F::cast_from(src[i]);
        let zero = F::from_int(0);
        let one = F::from_int(1);
        let y = match comptime!(op) {
            OpId::Exp => x.exp(),
            OpId::Log => x.ln(),
            OpId::Log1p => x.log1p(),
            OpId::Sqrt => x.sqrt(),
            OpId::Recip => one / x,
            OpId::Rsqrt => one / x.sqrt(),
            OpId::Sin => x.sin(),
            OpId::Cos => x.cos(),
            OpId::Tan => x.tan(),
            OpId::Asin => x.asin(),
            OpId::Acos => x.acos(),
            OpId::Atan => x.atan(),
            OpId::Sinh => x.sinh(),
            OpId::Cosh => x.cosh(),
            OpId::Tanh => x.tanh(),
            OpId::Asinh => x.asinh(),
            OpId::Acosh => x.acosh(),
            OpId::Atanh => x.atanh(),
            OpId::Erf => x.erf(),
            OpId::Floor => x.floor(),
            OpId::Ceil => x.ceil(),
            OpId::Trunc => x.trunc(),
            OpId::Neg => -x,
            OpId::Abs => x.abs(),
            OpId::Sign => {
                if x > zero {
                    one
                } else if x < zero {
                    -one
                } else {
                    x
                }
            }
            OpId::Relu => {
                if x < zero {
                    zero
                } else {
                    x
                }
            }
            OpId::Softplus => {
                if x > zero {
                    x + (-x).exp().log1p()
                } else {
                    x.exp().log1p()
                }
            }
            OpId::Sigmoid | OpId::Silu => {
                let e = (-x.abs()).exp();
                let s = if x < zero {
                    e / (one + e)
                } else {
                    one / (one + e)
                };
                if comptime!(op == OpId::Sigmoid) {
                    s
                } else if x.is_inf() && x < zero {
                    -zero
                } else {
                    x * s
                }
            }
            OpId::Gelu | OpId::GeluErf => {
                let t = if comptime!(op == OpId::GeluErf) {
                    (x / F::new(2.0f32).sqrt()).erf()
                } else {
                    (F::cast_from(0.7978845608028654f64)
                        * x
                        * (one + F::cast_from(0.044715f64) * x * x))
                        .tanh()
                };
                if x.is_inf() && x < zero {
                    -zero
                } else {
                    F::new(0.5f32) * x * (one + t)
                }
            }
            _ => unreachable!(),
        };
        dst[i] = T::cast_from(y);
    }
}

#[cube(launch)]
fn integer_unary<T: Numeric, U: Numeric>(src: &Array<T>, dst: &mut Array<T>, #[comptime] op: OpId) {
    let i = ABSOLUTE_POS;
    if i < dst.len() {
        let x = src[i];
        let z = T::from_int(0);
        let neg = T::cast_from(U::from_int(0) - U::cast_from(x));
        dst[i] = match comptime!(op) {
            OpId::Neg => neg,
            OpId::Abs => {
                if x < z {
                    neg
                } else {
                    x
                }
            }
            OpId::Relu => {
                if x < z {
                    z
                } else {
                    x
                }
            }
            OpId::Sign => {
                if x > z {
                    T::from_int(1)
                } else if x < z {
                    T::from_int(-1)
                } else {
                    z
                }
            }
            _ => x,
        };
    }
}

fn map(x: &Tensor, op: OpId) -> Result<Tensor> {
    let a = CudaStorage::dense(x)?;
    let out = CudaStorage::empty(a.device.clone(), a.len, a.dtype)?;
    if out.len > 0 {
        macro_rules! launch {
            ($kernel:ident,$t:ty,$acc:ty) => {
                $kernel::launch::<$t, $acc, CudaRuntime>(
                    &a.client(),
                    out.grid(),
                    CubeDim::new_1d(256),
                    a.arg(),
                    out.arg(),
                    op,
                )
            };
        }
        match a.dtype {
            DType::F32 => launch!(unary, f32, f32),
            DType::F64 => launch!(unary, f64, f64),
            DType::F16 => launch!(unary, half::f16, f32),
            DType::BF16 => launch!(unary, half::bf16, f32),
            DType::U8 => launch!(integer_unary, u8, u8),
            DType::U32 => launch!(integer_unary, u32, u32),
            DType::I16 => launch!(integer_unary, i16, u16),
            DType::I32 => launch!(integer_unary, i32, u32),
            DType::I64 => launch!(integer_unary, i64, u64),
        }
    }
    out.tensor(x.shape().clone())
}

macro_rules! unary_ops {
    ($($op:ident),*) => {$(
        impl Kernel<typed::$op> for CudaDevice {
            fn run(([x], (), _): <typed::$op as KernelSpec>::Args<'_>) -> Result<Tensor> {
                map(x, OpId::$op)
            }
        }
    )*};
}
unary_ops!(
    Neg, Abs, Sign, Floor, Ceil, Trunc, Relu, Exp, Log, Log1p, Sqrt, Recip, Rsqrt, Sin, Cos, Tan,
    Asin, Acos, Atan, Sinh, Cosh, Tanh, Asinh, Acosh, Atanh, Erf, Sigmoid, Silu, Gelu, GeluErf,
    Softplus
);

#[cube(launch)]
fn compare<T: Numeric>(a: &Array<T>, b: &Array<T>, out: &mut Array<u8>, #[comptime] op: OpId) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let x = a[i];
        let y = if b.len() == 1 { b[0] } else { b[i] };
        let yes = match comptime!(op) {
            OpId::Eq => x == y,
            OpId::Ne => x != y,
            OpId::Lt => x < y,
            OpId::Gt => x > y,
            OpId::Le => x <= y,
            OpId::Ge => x >= y,
            _ => unreachable!(),
        };
        out[i] = u8::cast_from(yes);
    }
}

#[cube(launch)]
fn extreme<T: Numeric>(a: &Array<T>, b: &Array<T>, out: &mut Array<T>, #[comptime] minimum: bool) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let x = a[i];
        let y = if b.len() == 1 { b[0] } else { b[i] };
        // Prefer a numeric operand over NaN and distinguish +0 and -0.
        let take_x = if minimum { x < y } else { x > y };
        let negative = 1.0f64 / f64::cast_from(x) < 0.0f64;
        out[i] = if take_x || f64::cast_from(y).is_nan() || (x == y && negative == minimum) {
            x
        } else {
            y
        };
    }
}

#[cube(launch)]
fn choose<T: Numeric>(mask: &Array<u8>, a: &Array<T>, b: &Array<T>, dst: &mut Array<T>) {
    let i = ABSOLUTE_POS;
    if i < dst.len() {
        dst[i] = if mask[i] != 0u8 { a[i] } else { b[i] };
    }
}

fn expanded(x: &Tensor, shape: &Shape) -> Result<CudaStorage> {
    CudaStorage::dense(&x.broadcast_as(shape.clone())?)
}

impl Kernel<typed::WhereCond> for CudaDevice {
    fn run(
        ([mask, x, y], (), (shape, dtype)): <typed::WhereCond as KernelSpec>::Args<'_>,
    ) -> Result<Tensor> {
        let m = expanded(mask, &shape)?;
        let a = expanded(x, &shape)?;
        let b = expanded(y, &shape)?;
        let out = CudaStorage::empty(a.device.clone(), a.len, dtype)?;
        if out.len > 0 {
            with_dtype!(dtype, |T| choose::launch::<T, CudaRuntime>(
                &a.client(),
                out.grid(),
                CubeDim::new_1d(256),
                m.arg(),
                a.arg(),
                b.arg(),
                out.arg()
            ));
        }
        out.tensor(shape)
    }
}

fn pair(a: CudaStorage, b: CudaStorage, plan: (Shape, DType), op: OpId) -> Result<Tensor> {
    let (shape, dtype) = plan;
    let out = CudaStorage::empty(a.device.clone(), a.len, dtype)?;
    if out.len > 0 {
        let client = a.client();
        let dim = CubeDim::new_1d(256);
        with_dtype!(a.dtype, |T| match op {
            OpId::Minimum | OpId::Maximum => extreme::launch::<T, CudaRuntime>(
                &client,
                out.grid(),
                dim,
                a.arg(),
                b.arg(),
                out.arg(),
                op == OpId::Minimum
            ),
            _ => compare::launch::<T, CudaRuntime>(
                &client,
                out.grid(),
                dim,
                a.arg(),
                b.arg(),
                out.arg(),
                op
            ),
        });
    }
    out.tensor(shape)
}

macro_rules! pairs {
    ($($op:ident, $scalar:ident;)+) => {$(
        impl Kernel<typed::$op> for CudaDevice {
            fn run(([x, y], (), plan): <typed::$op as KernelSpec>::Args<'_>) -> Result<Tensor> {
                pair(expanded(x, &plan.0)?, expanded(y, &plan.0)?, plan, OpId::$op)
            }
        }
        impl Kernel<typed::$scalar> for CudaDevice {
            fn run(([x], s, plan): <typed::$scalar as KernelSpec>::Args<'_>) -> Result<Tensor> {
                let a = CudaStorage::dense(x)?;
                let b = crate::tensor::ops::with_op_scalar!(s, |v| CudaStorage::upload(a.device.clone(), &[v]))?;
                pair(a, b, plan, OpId::$op)
            }
        }
    )+};
}
pairs! {
    Eq, EqScalar;
    Ne, NeScalar;
    Lt, LtScalar;
    Le, LeScalar;
    Gt, GtScalar;
    Ge, GeScalar;
    Minimum, MinimumScalar;
    Maximum, MaximumScalar;
}

// Recover exp(x)-1 near zero when the exponential rounds to a value near one.
#[cube]
fn exp_minus_one(x: f64) -> f64 {
    let e = x.exp();
    if e == 1.0f64 {
        x
    } else if x.abs() < 0.5f64 {
        (e - 1.0f64) * x / e.ln()
    } else {
        e - 1.0f64
    }
}

#[cube(launch)]
fn real<T: Numeric>(
    src: &Array<T>,
    rhs: &Array<T>,
    out: &mut Array<T>,
    param: f64,
    #[comptime] op: OpId,
) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let x = f64::cast_from(src[i]);
        let y = match comptime!(op) {
            OpId::Pow => x.powf(f64::cast_from(rhs[i])),
            OpId::Hypot => x.hypot(f64::cast_from(rhs[i])),
            OpId::Atan2 => x.atan2(f64::cast_from(rhs[i])),
            OpId::Powf => x.powf(param),
            OpId::Deg2Rad | OpId::Rad2Deg => x * param,
            OpId::Expm1 => exp_minus_one(x),
            OpId::Elu => {
                if x > 0.0f64 {
                    x
                } else {
                    param * exp_minus_one(x)
                }
            }
            OpId::LeakyRelu => {
                if x < 0.0f64 {
                    param * x
                } else {
                    x
                }
            }
            _ => unreachable!(),
        };
        out[i] = T::cast_from(y);
    }
}

fn math(x: &Tensor, y: Option<&Tensor>, shape: Shape, param: f64, op: OpId) -> Result<Tensor> {
    let a = expanded(x, &shape)?;
    let b = y.map(|t| expanded(t, &shape)).transpose()?;
    let out = CudaStorage::empty(a.device.clone(), a.len, a.dtype)?;
    if out.len > 0 {
        with_dtype!(a.dtype, |T| real::launch::<T, CudaRuntime>(
            &a.client(),
            out.grid(),
            CubeDim::new_1d(256),
            a.arg(),
            b.as_ref().unwrap_or(&a).arg(),
            out.arg(),
            param,
            op
        ));
    }
    out.tensor(shape)
}

macro_rules! point_ops {
    ($($op:ident: ($inputs:pat, $p:pat) => $kernel:ident($x:expr, $y:expr $(, $param:expr)?);)+) => {$(
        impl Kernel<typed::$op> for CudaDevice {
            fn run(($inputs, $p, (shape, _)): <typed::$op as KernelSpec>::Args<'_>) -> Result<Tensor> {
                $kernel($x, $y, shape, $($param,)? OpId::$op)
            }
        }
    )+};
}
point_ops! {
    BitwiseNot: ([x], ()) => bitwise(x, None);
    BitwiseAnd: ([x, y], ()) => bitwise(x, Some(y));
    BitwiseOr: ([x, y], ()) => bitwise(x, Some(y));
    BitwiseXor: ([x, y], ()) => bitwise(x, Some(y));
    // Pass the full f64 factors to avoid single-precision CubeCL angle constants.
    Deg2Rad: ([x], ()) => math(x, None, 1.0f64.to_radians());
    Rad2Deg: ([x], ()) => math(x, None, 1.0f64.to_degrees());
    Powf: ([x], p) => math(x, None, p);
    LeakyRelu: ([x], p) => math(x, None, p);
    Elu: ([x], p) => math(x, None, p);
    Expm1: ([x], ()) => math(x, None, 0.);
    Pow: ([x, y], ()) => math(x, Some(y), 0.);
    Atan2: ([x, y], ()) => math(x, Some(y), 0.);
    Hypot: ([x, y], ()) => math(x, Some(y), 0.);
}

#[cube(launch)]
fn bits<T: Int>(a: &Array<T>, b: &Array<T>, out: &mut Array<T>, #[comptime] op: OpId) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        out[i] = match comptime!(op) {
            OpId::BitwiseNot => !a[i],
            OpId::BitwiseAnd => a[i] & b[i],
            OpId::BitwiseOr => a[i] | b[i],
            OpId::BitwiseXor => a[i] ^ b[i],
            _ => unreachable!(),
        };
    }
}

fn bitwise(x: &Tensor, y: Option<&Tensor>, shape: Shape, op: OpId) -> Result<Tensor> {
    let a = expanded(x, &shape)?;
    let b = y.map(|v| expanded(v, &shape)).transpose()?;
    let out = CudaStorage::empty(a.device.clone(), a.len, a.dtype)?;
    if out.len > 0 {
        macro_rules! launch {
            ($t:ty) => {
                bits::launch::<$t, CudaRuntime>(
                    &a.client(),
                    out.grid(),
                    CubeDim::new_1d(256),
                    a.arg(),
                    b.as_ref().unwrap_or(&a).arg(),
                    out.arg(),
                    op,
                )
            };
        }
        match a.dtype {
            DType::U8 => launch!(u8),
            DType::I16 => launch!(u16),
            DType::I32 | DType::U32 => launch!(u32),
            DType::I64 => launch!(u64),
            dtype => {
                return Err(crate::Error::UnsupportedDTypeForOp {
                    op: op.name(),
                    dtype,
                });
            }
        }
    }
    out.tensor(shape)
}

impl Kernel<typed::Affine> for CudaDevice {
    fn run(([x], (mul, add), _): <typed::Affine as KernelSpec>::Args<'_>) -> Result<Tensor> {
        // Convert the scalar arguments once using the native dtype contract.
        macro_rules! apply {
            ($t:ty) => {
                x.mul_scalar(mul as $t)?.add_scalar(add as $t)
            };
        }
        match x.dtype() {
            DType::U8 => apply!(u8),
            DType::U32 => apply!(u32),
            DType::I16 => apply!(i16),
            DType::I32 => apply!(i32),
            DType::I64 => apply!(i64),
            DType::F16 => x
                .mul_scalar(f16::from_f64(mul))?
                .add_scalar(f16::from_f64(add)),
            DType::BF16 => x
                .mul_scalar(bf16::from_f64(mul))?
                .add_scalar(bf16::from_f64(add)),
            DType::F32 => apply!(f32),
            DType::F64 => apply!(f64),
        }
    }
}
