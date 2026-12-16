//! Scalar arithmetic contracts shared by tensor operations and native kernels.
use super::{BinaryOp, CmpOp, UnaryOp};
use crate::{Result, WithDType};

pub trait BinaryElement: Copy + Send + Sync + 'static {
    fn apply(op: BinaryOp, lhs: Self, rhs: Self) -> Result<Self>;
}

pub trait CmpElement: Copy + Send + Sync + 'static {
    fn compare(op: CmpOp, lhs: Self, rhs: Self) -> u8;
}

pub trait ReduceElement: Copy + Send + Sync + 'static {
    fn zero() -> Self;
    fn add(self, rhs: Self) -> Self;
    fn less(self, rhs: Self) -> bool;
    fn greater(self, rhs: Self) -> bool;
    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
    fn is_nan(self) -> bool {
        false
    }

    #[doc(hidden)]
    fn contiguous_extreme(first: Self, rest: &[Self], use_min: bool) -> Self {
        extreme_slice(first, rest, use_min)
    }
}

pub trait UnaryElement: Copy + Send + Sync + 'static {
    fn apply(op: UnaryOp, value: Self) -> Self;
}

pub(crate) trait Number: ReduceElement + WithDType {
    fn mul(self, other: Self) -> Self;
    fn integer(self) -> i128 {
        unreachable!("integer conversion on a floating-point kernel")
    }
    fn from_integer(_: i128) -> Self {
        unreachable!("integer conversion on a floating-point kernel")
    }
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Number for $t {
            fn mul(self, other: Self) -> Self { self.wrapping_mul(other) }
            fn integer(self) -> i128 { self as i128 }
            fn from_integer(v: i128) -> Self { v as Self }
        }
    )*};
}
integers!(u8, u32, i16, i32, i64);

macro_rules! floats {
    ($($t:ty),*) => {$(
        impl Number for $t {
            fn mul(self, other: Self) -> Self { self * other }
        }
    )*};
}
floats!(half::f16, half::bf16, f32, f64);

#[inline]
pub(crate) fn select_extreme<T: ReduceElement>(current: T, candidate: T, use_min: bool) -> T {
    // NaN is sticky and the first NaN wins. This keeps min/max and argmin/argmax
    // deterministic while making accidental NaNs visible to callers.
    if current.is_nan() {
        return current;
    }
    if candidate.is_nan() {
        return candidate;
    }
    let better = if use_min {
        candidate.less(current)
    } else {
        candidate.greater(current)
    };
    if better { candidate } else { current }
}
#[inline]
pub(crate) fn extreme_slice<T: ReduceElement>(first: T, rest: &[T], use_min: bool) -> T {
    rest.iter()
        .fold(first, |best, &item| select_extreme(best, item, use_min))
}
