use half::{bf16, f16};

use crate::Number;

#[derive(Clone, Copy)]
pub struct Tolerance {
    pub rtol: f64,
    pub atol: f64,
    pub equal_nan: bool,
}

pub trait Close: Copy {
    fn close(self, rhs: Self, tol: Tolerance) -> bool;
}

macro_rules! int_close {
    ($($ty:ty),+) => {$(
        impl Close for $ty {
            fn close(self, rhs:Self, tol:Tolerance) -> bool {
                // Subtract in the integer domain first. Converting both
                // operands to f64 would conflate adjacent large i64 values.
                let distance = i64::from(self).abs_diff(i64::from(rhs));
                let limit = tol.atol + tol.rtol * (rhs as f64).abs();
                distance <= limit as u64
            }
        }
    )+};
}
int_close!(u8, u32, i16, i32, i64);

fn close_f64(a: f64, b: f64, tol: Tolerance) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return tol.equal_nan && a.is_nan() && b.is_nan();
    }
    let diff = (a - b).abs();
    let limit = tol.atol + tol.rtol * b.abs();
    if diff.is_infinite() && limit.is_infinite() {
        // Avoid inf <= inf when the finite comparison overflows.
        (a * 0.5 - b * 0.5).abs() <= tol.atol * 0.5 + tol.rtol * (b.abs() * 0.5)
    } else {
        diff <= limit
    }
}

macro_rules! float_close {
    ($($ty:ty),+) => {$(
        impl Close for $ty {
            fn close(self, rhs: Self, tol: Tolerance) -> bool {
                close_f64(f64::from(self), f64::from(rhs), tol)
            }
        }
    )+};
}
float_close!(f16, bf16, f32, f64);

pub fn reduce<T: Number>(values: impl Iterator<Item = T>, mean: bool) -> T {
    if !mean {
        return values.fold(T::zero(), T::add);
    }
    if T::DTYPE.is_int() {
        let (sum, n) = values.fold((0i128, 0i128), |(s, n), v| (s + v.integer(), n + 1));
        T::from_integer(sum / n.max(1))
    } else {
        let (sum, n) = values.fold((0.0, 0usize), |(s, n), v| (s + v.to_f64(), n + 1));
        T::from_f64(sum / n.max(1) as f64)
    }
}

pub fn coordinates<T: Number>(
    x: &[T],
    dims: &[usize],
    out: &mut [&mut [i64]],
    matrix: bool,
) -> bool {
    let mut n = 0;
    for (i, &v) in x.iter().enumerate() {
        if v.to_f64() == 0. {
            continue;
        }
        let mut j = i;
        for axis in (0..dims.len()).rev() {
            let (col, pos) = if matrix {
                (0, n * dims.len() + axis)
            } else {
                (axis, n)
            };
            let Some(target) = out.get_mut(col).and_then(|c| c.get_mut(pos)) else {
                return false;
            };
            *target = (j % dims[axis]) as i64;
            j /= dims[axis];
        }
        n += 1;
    }
    out.iter()
        .all(|v| v.len() == if matrix { n * dims.len() } else { n })
}

pub fn one_hot<T: Copy>(
    labels: impl Iterator<Item = i64>,
    classes: usize,
    stride: usize,
    ignore: Option<i64>,
    on: T,
    off: T,
    out: &mut [T],
) -> Result<(), i64> {
    out.fill(off);
    for (i, label) in labels.enumerate() {
        if Some(label) == ignore {
            continue;
        }
        let c = usize::try_from(label)
            .ok()
            .filter(|&c| c < classes)
            .ok_or(label)?;
        out[(i / stride * classes + c) * stride + i % stride] = on;
    }
    Ok(())
}

/// Compact an unbroadcast mask directly into its exact-size destination.
/// A false result means the dynamic output cardinality was incorrect.
pub fn compact<T: Copy>(x: &[T], mask: &[u8], out: &mut [T]) -> bool {
    if x.len() != mask.len() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if mask.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected and the source and mask lengths agree.
        return unsafe { compact_avx2(x, mask, out) };
    }
    compact_scalar(x, mask, out)
}
fn compact_scalar<T: Copy>(x: &[T], mask: &[u8], out: &mut [T]) -> bool {
    let mut target = out.iter_mut();
    for (&v, &m) in x.iter().zip(mask) {
        if m != 0 {
            let Some(slot) = target.next() else {
                return false;
            };
            *slot = v;
        }
    }
    target.len() == 0
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compact_avx2<T: Copy>(x: &[T], mask: &[u8], out: &mut [T]) -> bool {
    use std::arch::x86_64::*;
    let mut written = 0usize;
    let (blocks, tail) = mask.as_chunks::<32>();
    for (row, flags) in blocks.iter().enumerate() {
        // SAFETY: each array has exactly 32 readable bytes. Alignment is optional.
        let v = unsafe { _mm256_loadu_si256(flags.as_ptr().cast()) };
        let mut active =
            !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())) as u32);
        let base = row * 32;
        if active == u32::MAX {
            let Some(target) = out.get_mut(written..written + 32) else {
                return false;
            };
            target.copy_from_slice(&x[base..base + 32]);
            written += 32;
        } else {
            while active != 0 {
                let Some(slot) = out.get_mut(written) else {
                    return false;
                };
                *slot = x[base + active.trailing_zeros() as usize];
                written += 1;
                active &= active - 1;
            }
        }
    }
    compact_scalar(&x[blocks.len() * 32..], tail, &mut out[written..])
}

pub fn count_hits<T: Default + PartialEq>(input: rivet_host::StridedBufferRef<'_, T>) -> usize {
    let values = input.storage();
    let layout = input.layout();
    let (split, len, stride) = layout.strided_suffix(0);
    layout
        .block_offsets(split)
        .map(|start| match stride {
            0 => {
                if values[start] != T::default() {
                    len
                } else {
                    0
                }
            }
            // Bound each partial sum to a byte so the compiler can count
            // multiple mask lanes at once without widening each flag.
            1 => values[start..start + len]
                .chunks(128)
                .map(|chunk| {
                    chunk
                        .iter()
                        .map(|v| u8::from(*v != T::default()))
                        .sum::<u8>() as usize
                })
                .sum(),
            _ => (0..len)
                .filter(|&i| values[start + i * stride] != T::default())
                .count(),
        })
        .sum()
}
