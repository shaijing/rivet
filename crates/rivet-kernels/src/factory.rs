//! Host factories write directly into caller-owned typed buffers.

use std::ops::Add;

use rivet_host::{AlignedBufferBuilder, BufferElement, StridedBufferRef};

use crate::ReduceElement;
use crate::counts::lerp;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid range step")]
    InvalidRangeStep,
    #[error("range overflow")]
    RangeOverflow,
    #[error(transparent)]
    Host(#[from] rivet_host::Error),
}
type Result<T> = std::result::Result<T, Error>;
/// Numeric element contract for integer and floating-point ranges.
pub trait RangeElement: BufferElement + PartialEq + PartialOrd + Add<Output = Self> {
    fn zero() -> Self;
    fn one() -> Self;
    fn checked_add(self, rhs: Self) -> Option<Self>;

    /// Validate the nonzero-step range and report its exact length if known.
    /// Floating-point ranges use repeated addition, so rounding determines
    /// how many elements are emitted.
    #[doc(hidden)]
    fn range_len(_start: Self, _end: Self, _step: Self) -> Result<Option<usize>> {
        Ok(None)
    }
}

macro_rules! impl_range_element_int {
    ($ty:ty) => {
        impl RangeElement for $ty {
            fn zero() -> Self {
                0
            }

            fn one() -> Self {
                1
            }

            fn checked_add(self, rhs: Self) -> Option<Self> {
                self.checked_add(rhs)
            }

            fn range_len(start: Self, end: Self, step: Self) -> Result<Option<usize>> {
                let distance = i128::from(end) - i128::from(start);
                let step = i128::from(step);
                if step == 0 {
                    return Err(Error::InvalidRangeStep);
                }
                if distance.signum() != step.signum() {
                    return Ok(Some(0));
                }
                let len = distance.unsigned_abs().div_ceil(step.unsigned_abs());
                usize::try_from(len)
                    .map(Some)
                    .map_err(|_| Error::RangeOverflow)
            }
        }
    };
}

macro_rules! impl_range_element_float {
    ($ty:ty) => {
        impl RangeElement for $ty {
            fn zero() -> Self {
                Self::default()
            }

            fn one() -> Self {
                Self::from(1u8)
            }

            fn checked_add(self, rhs: Self) -> Option<Self> {
                let next = self + rhs;
                next.is_finite().then_some(next)
            }

            fn range_len(start: Self, end: Self, step: Self) -> Result<Option<usize>> {
                if !start.is_finite() || !end.is_finite() || !step.is_finite() {
                    return Err(Error::RangeOverflow);
                }
                // Reject ranges larger than an addressable allocation before
                // the repeated-addition loop. Scale first if subtraction overflows.
                let (a, b, step) = (f64::from(start), f64::from(end), f64::from(step));
                let distance = b - a;
                let estimate = if distance.is_finite() {
                    distance / step
                } else {
                    b / step - a / step
                };
                if estimate > (isize::MAX as usize / size_of::<Self>()) as f64 {
                    return Err(Error::RangeOverflow);
                }
                Ok(None)
            }
        }
    };
}

impl_range_element_int!(u8);
impl_range_element_int!(u32);
impl_range_element_int!(i16);
impl_range_element_int!(i32);
impl_range_element_int!(i64);
impl_range_element_float!(f32);
impl_range_element_float!(f64);

impl_range_element_float!(half::bf16);
impl_range_element_float!(half::f16);

/// A numeric endpoint that can be interpolated without converting integer
/// endpoints to floating point.
pub trait LinspaceElement: BufferElement {
    #[doc(hidden)]
    fn interpolate(start: Self, end: Self, index: usize, intervals: usize) -> Self;
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl LinspaceElement for $t {
            fn interpolate(a: Self, b: Self, i: usize, n: usize) -> Self {
                // The allocation bounds n to isize::MAX. Both weighted terms
                // and their sum fit in i128 even for opposite i64 endpoints.
                ((i128::from(a) * (n - i) as i128 + i128::from(b) * i as i128)
                    / n as i128) as Self
            }
        }
    )*};
}
integers!(u8, u32, i16, i32, i64);

macro_rules! floats {
    ($($t:ty),*) => {$(
        impl LinspaceElement for $t {
            fn interpolate(a: Self, b: Self, i: usize, n: usize) -> Self {
                <Self as ReduceElement>::from_f64(lerp(f64::from(a), f64::from(b), i, n))
            }
        }
    )*};
}
floats!(half::bf16, half::f16, f32, f64);

pub fn write_range<T: RangeElement>(
    mut current: T,
    step: T,
    len: usize,
    out: &mut AlignedBufferBuilder<T>,
) -> Result<()> {
    for _ in 0..len {
        out.write_next(current)?;
        current = current.checked_add(step).ok_or(Error::RangeOverflow)?;
    }
    Ok(())
}
pub fn floating_range<D: RangeElement>(start: D, end: D, step: D) -> Result<Vec<D>> {
    let increasing = step > D::zero();
    let mut current = start;
    let mut values = Vec::new();
    while if increasing {
        current < end
    } else {
        current > end
    } {
        values.push(current);
        let next = current.checked_add(step).ok_or(Error::RangeOverflow)?;
        if (increasing && next <= current) || (!increasing && next >= current) {
            return Err(Error::RangeOverflow);
        }
        current = next;
    }

    Ok(values)
}
fn intervals(steps: usize, endpoint: bool) -> usize {
    if endpoint {
        steps.saturating_sub(1).max(1)
    } else {
        steps
    }
}
pub fn linspace<T: LinspaceElement>(
    start: T,
    end: T,
    steps: usize,
    endpoint: bool,
) -> impl ExactSizeIterator<Item = T> {
    let n = intervals(steps, endpoint);
    (0..steps).map(move |i| T::interpolate(start, end, i, n))
}
pub fn logspace<T: ReduceElement>(
    start: f64,
    end: f64,
    steps: usize,
    base: f64,
    endpoint: bool,
) -> impl ExactSizeIterator<Item = T> {
    let n = intervals(steps, endpoint);
    (0..steps).map(move |i| T::from_f64(base.powf(lerp(start, end, i, n))))
}
pub fn eye<T: RangeElement>(
    rows: usize,
    cols: usize,
    diagonal: isize,
    out: &mut AlignedBufferBuilder<T>,
) -> rivet_host::Result<()> {
    if cols == 0 {
        return Ok(());
    }
    for row in 0..rows {
        if let Some(col) = row.checked_add_signed(diagonal).filter(|&i| i < cols) {
            out.extend_repeated(T::zero(), col)?;
            out.write_next(T::one())?;
            out.extend_repeated(T::zero(), cols - col - 1)?;
        } else {
            out.extend_repeated(T::zero(), cols)?;
        }
    }
    Ok(())
}
// Return the half-open interval retained in a row without overflowing on
// isize::MIN or on offsets larger than the matrix width.
fn interval(row: usize, cols: usize, diagonal: isize, upper: bool) -> (usize, usize) {
    let cutoff = row as i128 + diagonal as i128;
    if upper {
        (cutoff.clamp(0, cols as i128) as usize, cols)
    } else {
        (0, (cutoff + 1).clamp(0, cols as i128) as usize)
    }
}

pub fn triangle_mask(
    shape: &[usize],
    diagonal: isize,
    upper: bool,
    out: &mut AlignedBufferBuilder<u8>,
) -> rivet_host::Result<()> {
    let [.., rows, cols] = *shape else {
        return Err(rivet_host::Error::BufferLength {
            expected: 2,
            actual: shape.len(),
        });
    };
    let count = rivet_host::checked_element_count(shape)?;
    if count == 0 {
        return Ok(());
    }
    for _ in 0..count / (rows * cols) {
        for row in 0..rows {
            let (lo, hi) = interval(row, cols, diagonal, upper);
            out.extend_repeated(1u8, lo)?;
            out.extend_repeated(0, hi - lo)?;
            out.extend_repeated(1, cols - hi)?;
        }
    }
    Ok(())
}
pub fn diag<T: Copy + Default>(
    x: StridedBufferRef<'_, T>,
    offset: isize,
    out: &mut AlignedBufferBuilder<T>,
) -> rivet_host::Result<()> {
    let side = x
        .layout()
        .checked_elem_count()?
        .checked_add(offset.unsigned_abs())
        .ok_or(rivet_host::Error::ShapeElementCountOverflow)?;
    let size = side
        .checked_mul(side)
        .ok_or(rivet_host::Error::ShapeElementCountOverflow)?;
    let mut cursor = 0;
    for (i, &value) in x.iter().enumerate() {
        let index = if offset < 0 {
            (i + offset.unsigned_abs()) * side + i
        } else {
            i * side + i + offset as usize
        };
        out.extend_repeated(T::default(), index - cursor)?;
        out.write_next(value)?;
        cursor = index + 1;
    }
    out.extend_repeated(T::default(), size - cursor)
}
