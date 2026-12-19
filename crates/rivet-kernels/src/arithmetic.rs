pub fn round_integer(value: i128, scale: i128) -> i128 {
    let quotient = value / scale;
    let twice = 2 * (value % scale).abs();
    let adjust = twice > scale || (twice == scale && quotient % 2 != 0);
    (quotient + if adjust { value.signum() } else { 0 }) * scale
}

use crate::{Broadcast, Number};
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub enum Division {
    Trunc,
    Floor,
    Mod,
    Rem,
}

pub fn divide(a: i128, b: i128, kind: Division) -> Option<i128> {
    if b == 0 {
        return None;
    }
    let r = a.wrapping_rem(b);
    let adjust = r != 0 && (r < 0) != (b < 0);
    Some(match kind {
        Division::Trunc => a.wrapping_div(b),
        Division::Floor => a.wrapping_div(b) - i128::from(adjust),
        Division::Rem => r,
        Division::Mod => {
            if adjust {
                r + b
            } else {
                r
            }
        }
    })
}

pub fn powi<T: Number>(base: T, exponent: i64) -> Option<T> {
    if T::DTYPE.is_float() {
        let n = i32::try_from(exponent).ok()?;
        let x = base.to_f64();
        let y = x.powi(n);
        // Avoid overflow in the intermediate positive power.
        return Some(T::from_f64(if n < 0 && y == 0.0 && x.is_finite() {
            let inv = x.recip();
            inv.powi(-(n + 1)) * inv
        } else {
            y
        }));
    }
    let mut n = u64::try_from(exponent).ok()?;
    let mut a = base;
    let mut value = T::from_integer(1);
    while n != 0 {
        if n & 1 != 0 {
            value = value.mul(a)
        }
        n >>= 1;
        a = a.mul(a);
    }
    Some(value)
}

pub fn binary<T: Copy, E>(
    a: &[T],
    left: &Broadcast,
    b: &[T],
    right: &Broadcast,
    out: &mut [T],
    f: impl Fn(T, T) -> Result<T, E>,
) -> Result<(), E> {
    for (i, y) in out.iter_mut().enumerate() {
        *y = f(a[left.offset(i)], b[right.offset(i)])?;
    }
    Ok(())
}

/// Split large independent maps into contiguous chunks, keeping short
/// arrays on the calling thread. No reduction order changes.
pub fn affine<T: Number>(x: &[T], mul: T, add: T, out: &mut [T]) {
    assert_eq!(x.len(), out.len());
    let run = |x: &[T], y: &mut [T]| {
        for (&a, b) in x.iter().zip(y) {
            *b = a.mul(mul).add(add)
        }
    };
    if x.len() >= 262144 && rayon::current_thread_index().is_none() {
        x.par_chunks(65536)
            .zip(out.par_chunks_mut(65536))
            .for_each(|(a, b)| run(a, b))
    } else {
        run(x, out)
    }
}
