//! Scalar reduction semantics for each supported dtype.
use crate::tensor::ops::element::ReduceElement;

macro_rules! impl_reduce_int {
    ($ty:ty) => {
        impl ReduceElement for $ty {
            fn zero() -> Self {
                0
            }

            fn add(self, rhs: Self) -> Self {
                self.wrapping_add(rhs)
            }

            fn less(self, rhs: Self) -> bool {
                self < rhs
            }

            fn greater(self, rhs: Self) -> bool {
                self > rhs
            }

            fn to_f64(self) -> f64 {
                self as f64
            }

            fn from_f64(value: f64) -> Self {
                value as $ty
            }
        }
    };
}

macro_rules! impl_reduce_float {
    ($ty:ty $(, $kernel:path)?) => {
        impl ReduceElement for $ty {
            fn zero() -> Self {
                0.0
            }

            fn add(self, rhs: Self) -> Self {
                self + rhs
            }

            fn less(self, rhs: Self) -> bool {
                self < rhs
            }

            fn greater(self, rhs: Self) -> bool {
                self > rhs
            }

            fn to_f64(self) -> f64 {
                self as f64
            }

            fn from_f64(value: f64) -> Self {
                value as $ty
            }

            fn is_nan(self) -> bool {
                self.is_nan()
            }

            $(
                #[cfg(target_arch = "x86_64")]
                fn contiguous_extreme(first: Self, rest: &[Self], use_min: bool) -> Self {
                    $kernel(first, rest, use_min)
                }
            )?
        }
    };
}

impl_reduce_int!(u8);
impl_reduce_int!(u32);
impl_reduce_int!(i16);
impl_reduce_int!(i32);
impl_reduce_int!(i64);
impl_reduce_float!(f32, super::simd::f32_extreme);
impl_reduce_float!(f64);

impl ReduceElement for half::f16 {
    fn zero() -> Self {
        Self::from_f32(0.0)
    }

    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    fn less(self, rhs: Self) -> bool {
        self < rhs
    }

    fn greater(self, rhs: Self) -> bool {
        self > rhs
    }

    fn to_f64(self) -> f64 {
        self.to_f64()
    }

    fn from_f64(value: f64) -> Self {
        Self::from_f64(value)
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }
}

impl ReduceElement for half::bf16 {
    fn zero() -> Self {
        Self::from_f32(0.0)
    }

    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    fn less(self, rhs: Self) -> bool {
        self < rhs
    }

    fn greater(self, rhs: Self) -> bool {
        self > rhs
    }

    fn to_f64(self) -> f64 {
        self.to_f64()
    }

    fn from_f64(value: f64) -> Self {
        Self::from_f64(value)
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }
}
