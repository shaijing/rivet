//! CPU computations on slices. Callers own layout conversion and allocation.

pub mod buffer;

pub mod arithmetic;
mod element;
pub mod factory;
pub mod float;
pub mod ordering;
#[cfg(target_arch = "x86_64")]
mod simd;
pub mod stats;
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

pub trait Number: ReduceElement {
    const IS_INTEGER: bool;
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
            const IS_INTEGER: bool = true;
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
            const IS_INTEGER: bool = false;
            fn mul(self, other: Self) -> Self { self * other }
        }
    )*};
}
floats!(half::f16, half::bf16, f32, f64);

#[inline]
pub fn select_extreme<T: ReduceElement>(current: T, candidate: T, use_min: bool) -> T {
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
pub fn extreme_slice<T: ReduceElement>(first: T, rest: &[T], use_min: bool) -> T {
    rest.iter()
        .fold(first, |best, &item| select_extreme(best, item, use_min))
}

/// Map a row-major linear index onto the axes of a broadcast input.
pub struct Broadcast {
    strides: Vec<(usize, usize)>,
    identity: bool,
}
impl Broadcast {
    pub fn new(src: &[usize], dst: &[usize]) -> Option<Self> {
        if src == dst {
            return Some(Self {
                strides: vec![],
                identity: true,
            });
        }
        if src.len() > dst.len() {
            return None;
        }
        let mut strides = Vec::new();
        let mut stride = 1usize;
        for (&n, &m) in src.iter().rev().zip(dst.iter().rev()) {
            if n != 1 && n != m {
                return None;
            }
            strides.push((m, if n == 1 { 0 } else { stride }));
            stride = stride.checked_mul(n)?;
        }
        Some(Self {
            strides,
            identity: false,
        })
    }
    #[inline]
    pub fn offset(&self, mut i: usize) -> usize {
        if self.identity {
            return i;
        }
        let mut result = 0;
        for &(width, stride) in &self.strides {
            result += (i % width) * stride;
            i /= width;
        }
        result
    }
}
pub mod contraction;
pub mod counts;
pub mod indexing;
#[cfg(feature = "rivet-blas-sys")]
pub mod lapack;
pub mod mask;
pub mod quantization;
pub mod sampling;
pub mod sequence;
pub mod spatial;
pub mod spectral;

#[cfg(feature = "rivet-blas-sys")]
pub mod linalg;

mod workspace;
pub use crate::workspace::Workspace;
