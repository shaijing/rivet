//! Bind scalar arithmetic before iterating over a layout. Only the storage
//! dtype is selected at runtime.
use super::map::map_pair;
use super::map::map_single;
use super::map::where_map;
use crate::host_kernels::storage::{HostStorage, aligned};
use crate::host_kernels::{HostElement, IntoHostStorageBuffer};
use crate::tensor::ops::element::BinaryElement;
use crate::tensor::ops::element::CmpElement;
use crate::tensor::ops::element::UnaryElement;
use crate::tensor::ops::{BinaryOp, CmpOp, UnaryOp, with_op_scalar};
use crate::{DType, Error, LayoutRef, Result};
use half::{bf16, f16};

trait Arithmetic: HostElement + Copy {
    fn add(a: Self, b: Self) -> Result<Self>;
    fn sub(a: Self, b: Self) -> Result<Self>;
    fn mul(a: Self, b: Self) -> Result<Self>;
    fn div(a: Self, b: Self) -> Result<Self>;
    fn minimum(a: Self, b: Self) -> Result<Self>;
    fn maximum(a: Self, b: Self) -> Result<Self>;
    fn neg(a: Self) -> Self;
    fn abs(a: Self) -> Self;
}
macro_rules! integer {
    ($ty:ty, $abs:expr) => {
        impl Arithmetic for $ty {
            fn add(a: Self, b: Self) -> Result<Self> {
                Ok(a.wrapping_add(b))
            }
            fn sub(a: Self, b: Self) -> Result<Self> {
                Ok(a.wrapping_sub(b))
            }
            fn mul(a: Self, b: Self) -> Result<Self> {
                Ok(a.wrapping_mul(b))
            }
            fn div(a: Self, b: Self) -> Result<Self> {
                if b == 0 {
                    return Err(Error::DivisionByZero {
                        dtype: <Self as crate::WithDType>::DTYPE,
                    });
                }
                Ok(a.wrapping_div(b))
            }
            fn minimum(a: Self, b: Self) -> Result<Self> {
                Ok(a.min(b))
            }
            fn maximum(a: Self, b: Self) -> Result<Self> {
                Ok(a.max(b))
            }
            fn neg(a: Self) -> Self {
                a.wrapping_neg()
            }
            fn abs(a: Self) -> Self {
                $abs(a)
            }
        }
    };
}
integer!(u8, std::convert::identity);
integer!(u32, std::convert::identity);
integer!(i16, i16::wrapping_abs);
integer!(i32, i32::wrapping_abs);
integer!(i64, i64::wrapping_abs);
// Prefer the numeric operand over a single NaN. Use a deterministic
// signed-zero tie break on every floating storage type.
macro_rules! float_extreme {
    ($lhs:expr, $rhs:expr, $min:expr) => {{
        if $lhs.is_nan() {
            $rhs
        } else if $rhs.is_nan()
            || (if $min { $lhs < $rhs } else { $lhs > $rhs })
            || ($lhs == $rhs && $lhs.is_sign_negative() == $min)
        {
            $lhs
        } else {
            $rhs
        }
    }};
}

macro_rules! floating {
    ($ty:ty, $abs:expr) => {
        impl Arithmetic for $ty {
            fn add(a: Self, b: Self) -> Result<Self> {
                Ok(a + b)
            }
            fn sub(a: Self, b: Self) -> Result<Self> {
                Ok(a - b)
            }
            fn mul(a: Self, b: Self) -> Result<Self> {
                Ok(a * b)
            }
            fn div(a: Self, b: Self) -> Result<Self> {
                Ok(a / b)
            }
            fn minimum(a: Self, b: Self) -> Result<Self> {
                Ok(float_extreme!(a, b, true))
            }
            fn maximum(a: Self, b: Self) -> Result<Self> {
                Ok(float_extreme!(a, b, false))
            }
            fn neg(a: Self) -> Self {
                -a
            }
            fn abs(a: Self) -> Self {
                ($abs)(a)
            }
        }
    };
}
floating!(f32, f32::abs);
floating!(f64, f64::abs);
floating!(f16, |v: f16| f16::from_f32(v.to_f32().abs()));
floating!(bf16, |v: bf16| bf16::from_f32(v.to_f32().abs()));

trait Compare: PartialOrd + Sized {
    fn eq(a: Self, b: Self) -> u8 {
        u8::from(a == b)
    }
    fn ne(a: Self, b: Self) -> u8 {
        u8::from(a != b)
    }
    fn lt(a: Self, b: Self) -> u8 {
        u8::from(a < b)
    }
    fn le(a: Self, b: Self) -> u8 {
        u8::from(a <= b)
    }
    fn gt(a: Self, b: Self) -> u8 {
        u8::from(a > b)
    }
    fn ge(a: Self, b: Self) -> u8 {
        u8::from(a >= b)
    }
}
impl<T: PartialOrd> Compare for T {}

// Keep the public enum-based scalar API separate from the tensor loops.
macro_rules! scalar_api {
    ($ty:ty,$variant:ident) => {
        impl BinaryElement for $ty {
            fn apply(op: BinaryOp, a: Self, b: Self) -> Result<Self> {
                match op {
                    BinaryOp::Add => Arithmetic::add(a, b),
                    BinaryOp::Sub => Arithmetic::sub(a, b),
                    BinaryOp::Mul => Arithmetic::mul(a, b),
                    BinaryOp::Div => Arithmetic::div(a, b),
                    BinaryOp::Minimum => Arithmetic::minimum(a, b),
                    BinaryOp::Maximum => Arithmetic::maximum(a, b),
                }
            }
        }
        impl UnaryElement for $ty {
            fn apply(op: UnaryOp, a: Self) -> Self {
                match op {
                    UnaryOp::Neg => Arithmetic::neg(a),
                    UnaryOp::Abs => Arithmetic::abs(a),
                }
            }
        }
        impl CmpElement for $ty {
            fn compare(op: CmpOp, a: Self, b: Self) -> u8 {
                match op {
                    CmpOp::Eq => Compare::eq(a, b),
                    CmpOp::Ne => Compare::ne(a, b),
                    CmpOp::Lt => Compare::lt(a, b),
                    CmpOp::Le => Compare::le(a, b),
                    CmpOp::Gt => Compare::gt(a, b),
                    CmpOp::Ge => Compare::ge(a, b),
                }
            }
        }
    };
}
crate::tensor::for_each_dtype!(scalar_api);

macro_rules! with_values {
    ($storage:expr, |$v:ident| $body:expr) => {
        match $storage {
            HostStorage::U8($v) => $body,
            HostStorage::U32($v) => $body,
            HostStorage::I16($v) => $body,
            HostStorage::I32($v) => $body,
            HostStorage::I64($v) => $body,
            HostStorage::BF16($v) => $body,
            HostStorage::F16($v) => $body,
            HostStorage::F32($v) => $body,
            HostStorage::F64($v) => $body,
        }
    };
}
fn pair<T: HostElement + Copy, U: IntoHostStorageBuffer>(
    a: &[T],
    l: LayoutRef<'_>,
    y: &HostStorage,
    r: LayoutRef<'_>,
    op: impl Fn(T, T) -> Result<U>,
) -> Result<HostStorage> {
    let b = T::host_storage_as_slice(y)?;
    map_pair(a, l, b, r, op).map(U::into_host_storage_buffer)
}
macro_rules! pair {
    ($x:expr,$l:expr,$y:expr,$r:expr,Compare::$op:ident) => {
        with_values!($x, |v| pair(v, $l, $y, $r, |a, b| Ok(Compare::$op(a, b))))
    };
    ($x:expr,$l:expr,$y:expr,$r:expr,$op:path) => {
        with_values!($x, |v| pair(v, $l, $y, $r, $op))
    };
}
macro_rules! single {
    ($x:expr,$l:expr,$op:path) => {
        with_values!($x, |v| map_single(v, $l, |x| Ok($op(x)))
            .map(IntoHostStorageBuffer::into_host_storage_buffer))
    };
}
fn scalar<T: HostElement + Copy, U: IntoHostStorageBuffer>(
    x: &HostStorage,
    l: LayoutRef<'_>,
    value: T,
    op: impl Fn(T, T) -> Result<U>,
) -> Result<HostStorage> {
    let values = T::host_storage_as_slice(x)?;
    map_single(values, l, |a| op(a, value)).map(U::into_host_storage_buffer)
}
macro_rules! scalar {
    ($x:expr,$l:expr,$s:expr,Compare::$op:ident) => {
        with_op_scalar!($s, |v| scalar($x, $l, v, |a, b| Ok(Compare::$op(a, b))))
    };
    ($x:expr,$l:expr,$s:expr,$op:path) => {
        with_op_scalar!($s, |v| scalar($x, $l, v, $op))
    };
}
host_kernels! { KERNELS;
    ALL => [
        WhereCond: Point(|[(x, l), (y, r), (z, s)]|
            HostStorage::where_cond(x, l, y, r, z, s)),
        Minimum: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Arithmetic::minimum)),
        Maximum: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Arithmetic::maximum)),
        Add: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Arithmetic::add)),
        Sub: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Arithmetic::sub)),
        Mul: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Arithmetic::mul)),
        Div: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Arithmetic::div)),
        Neg: Point(|[(x, l)]| single!(x, l, Arithmetic::neg)),
        Abs: Point(|[(x, l)]| single!(x, l, Arithmetic::abs)),
        Eq: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Compare::eq)),
        Ne: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Compare::ne)),
        Lt: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Compare::lt)),
        Le: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Compare::le)),
        Gt: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Compare::gt)),
        Ge: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Compare::ge)),
        AddScalar: Parameter(|(x, l), s| scalar!(x, l, s, Arithmetic::add)),
        SubScalar: Parameter(|(x, l), s| scalar!(x, l, s, Arithmetic::sub)),
        MulScalar: Parameter(|(x, l), s| scalar!(x, l, s, Arithmetic::mul)),
        DivScalar: Parameter(|(x, l), s| scalar!(x, l, s, Arithmetic::div)),
        MinimumScalar: Parameter(|(x, l), s| scalar!(x, l, s, Arithmetic::minimum)),
        MaximumScalar: Parameter(|(x, l), s| scalar!(x, l, s, Arithmetic::maximum)),
        EqScalar: Parameter(|(x, l), s| scalar!(x, l, s, Compare::eq)),
        NeScalar: Parameter(|(x, l), s| scalar!(x, l, s, Compare::ne)),
        LtScalar: Parameter(|(x, l), s| scalar!(x, l, s, Compare::lt)),
        LeScalar: Parameter(|(x, l), s| scalar!(x, l, s, Compare::le)),
        GtScalar: Parameter(|(x, l), s| scalar!(x, l, s, Compare::gt)),
        GeScalar: Parameter(|(x, l), s| scalar!(x, l, s, Compare::ge)),
        RdivScalar: Composite,
        RsubScalar: Composite,
        PowiScalar: Composite,
    ],
}

trait PointwiseOps: Sized {
    fn where_cond(
        condition: &Self,
        condition_layout: LayoutRef<'_>,
        on_true: &Self,
        true_layout: LayoutRef<'_>,
        on_false: &Self,
        false_layout: LayoutRef<'_>,
    ) -> Result<Self>;
}

impl PointwiseOps for HostStorage {
    fn where_cond(
        condition: &Self,
        condition_layout: LayoutRef<'_>,
        on_true: &Self,
        true_layout: LayoutRef<'_>,
        on_false: &Self,
        false_layout: LayoutRef<'_>,
    ) -> Result<Self> {
        let Self::U8(condition) = condition else {
            return Err(Error::UnexpectedDType {
                expected: DType::U8,
                actual: condition.dtype(),
            });
        };

        macro_rules! dispatch {
            ($variant:ident, $ty:ty) => {
                match (on_true, on_false) {
                    (Self::$variant(on_true), Self::$variant(on_false)) => {
                        Ok(Self::$variant(aligned(where_map(
                            condition,
                            condition_layout,
                            on_true,
                            true_layout,
                            on_false,
                            false_layout,
                        )?)?))
                    }
                    _ => Err(Error::DTypeMismatch {
                        lhs: on_true.dtype(),
                        rhs: on_false.dtype(),
                    }),
                }
            };
        }

        match on_true.dtype() {
            DType::U8 => dispatch!(U8, u8),
            DType::U32 => dispatch!(U32, u32),
            DType::I16 => dispatch!(I16, i16),
            DType::I32 => dispatch!(I32, i32),
            DType::I64 => dispatch!(I64, i64),
            DType::BF16 => dispatch!(BF16, bf16),
            DType::F16 => dispatch!(F16, f16),
            DType::F32 => dispatch!(F32, f32),
            DType::F64 => dispatch!(F64, f64),
        }
    }
}
