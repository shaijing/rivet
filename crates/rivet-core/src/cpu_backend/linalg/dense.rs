//! Pivoted dense factorizations. Inputs can be arbitrary views. One F64
//! workspace per call serves every batch and every right-hand side.
use super::{AlignedBuffer, AlignedBufferBuilder, Input, LinearFloat};
use crate::{Error, Result, Shape};

pub(crate) fn square_size(shape: &Shape, op: &'static str) -> Result<usize> {
    match shape.dims() {
        [.., m, n] if m == n => Ok(*n),
        _ => Err(Error::InvalidArgument {
            op,
            reason: "expected square matrices with shape [..., n, n]",
        }),
    }
}

/// Packed row-major PA=LU with zero-based row interchanges. Continue past
/// zero pivots for rank-deficient factorizations, returning the first one.
pub(crate) fn lu_factor(
    a: &mut [f64],
    rows: usize,
    cols: usize,
    pivots: &mut [usize],
) -> Option<usize> {
    debug_assert_eq!(a.len(), rows * cols);
    debug_assert_eq!(pivots.len(), rows.min(cols));
    let mut singular = None;
    for (k, pivot) in pivots.iter_mut().enumerate() {
        let mut row = k;
        for i in k + 1..rows {
            if a[i * cols + k].abs() > a[row * cols + k].abs() {
                row = i;
            }
        }
        *pivot = row;
        if a[row * cols + k] == 0. {
            singular.get_or_insert(k);
            continue;
        }
        if row != k {
            for j in 0..cols {
                a.swap(k * cols + j, row * cols + j);
            }
        }
        for i in k + 1..rows {
            let factor = a[i * cols + k] / a[k * cols + k];
            a[i * cols + k] = factor;
            for j in k + 1..cols {
                a[i * cols + j] -= factor * a[k * cols + j];
            }
        }
    }
    singular
}

fn scratch<T: Copy + Default>(len: usize) -> Result<AlignedBuffer<T>> {
    let mut buffer = AlignedBufferBuilder::new(len)?;
    buffer.extend_repeated(T::default(), len)?;
    buffer.finish()
}

fn read<T: LinearFloat>(x: Input<'_, T>, offset: usize, values: &mut [f64]) {
    let rank = x.layout.dims().len();
    let [rows, cols] = x.layout.dims()[rank - 2..] else {
        unreachable!()
    };
    let sr = x.layout.stride()[rank - 2];
    let sc = x.layout.stride()[rank - 1];
    for i in 0..rows {
        for j in 0..cols {
            values[i * cols + j] = x.values[offset + i * sr + j * sc].to_f64();
        }
    }
}

// Apply P to all columns, then solve the unit lower and upper systems.
fn solve_lu(lu: &[f64], pivots: &[usize], b: &mut [f64], cols: usize) {
    let n = pivots.len();
    for (i, &pivot) in pivots.iter().enumerate() {
        if i != pivot {
            for j in 0..cols {
                b.swap(i * cols + j, pivot * cols + j);
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            let coeff = lu[i * n + k];
            for j in 0..cols {
                b[i * cols + j] -= coeff * b[k * cols + j];
            }
        }
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            let coeff = lu[i * n + k];
            for j in 0..cols {
                b[i * cols + j] -= coeff * b[k * cols + j];
            }
        }
        for j in 0..cols {
            b[i * cols + j] /= lu[i * n + i];
        }
    }
}

pub(crate) fn solve<T: LinearFloat>(
    a: Input<'_, T>,
    rhs: Input<'_, T>,
) -> Result<AlignedBuffer<T>> {
    let n = square_size(a.layout.shape(), "solve")?;
    let split = a.layout.dims().len() - 2;
    let dims = rhs.layout.dims();
    if dims.len() != split + 2 || dims[split] != n || dims[..split] != a.layout.dims()[..split] {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.layout.dims().to_vec(),
            rhs: dims.to_vec(),
        });
    }
    let mut out = AlignedBufferBuilder::new(rhs.layout.checked_elem_count()?)?;
    if a.layout.checked_elem_count()? == 0 {
        return out.finish();
    }
    let cols = dims[split + 1];
    let mut lu = scratch::<f64>(n * n)?;
    let mut pivots = scratch::<usize>(n)?;
    let mut work = scratch::<f64>(n * cols)?;
    let mut cached = None;
    let pairs = a
        .layout
        .block_offsets(split)
        .zip(rhs.layout.block_offsets(split));
    for (batch, (base, offset)) in pairs.enumerate() {
        if cached != Some(base) {
            read(a, base, lu.as_mut_slice());
            if let Some(index) = lu_factor(lu.as_mut_slice(), n, n, pivots.as_mut_slice()) {
                return Err(if split == 0 {
                    Error::SingularMatrix { index }
                } else {
                    Error::BatchedSingularMatrix { batch, index }
                });
            }
            cached = Some(base);
        }
        read(rhs, offset, work.as_mut_slice());
        solve_lu(&lu, &pivots, work.as_mut_slice(), cols);
        out.extend_exact(work.iter().copied().map(T::from_f64))?;
    }
    out.finish()
}

pub(crate) struct Determinants<T> {
    pub values: AlignedBuffer<T>,
    pub signs: Option<AlignedBuffer<T>>,
    #[cfg(feature = "autograd")]
    pub needs_minors: bool,
}

pub(crate) fn determinants<T: LinearFloat>(a: Input<'_, T>, log: bool) -> Result<Determinants<T>> {
    let n = square_size(a.layout.shape(), "det")?;
    let split = a.layout.dims().len() - 2;
    let count = crate::shape::checked_element_count(&a.layout.dims()[..split])?;
    let mut values = AlignedBufferBuilder::new(count)?;
    let mut signs = log.then(|| AlignedBufferBuilder::new(count)).transpose()?;
    #[cfg(feature = "autograd")]
    let mut needs_minors = false;
    #[cfg(feature = "autograd")]
    let normal = if size_of::<T>() == size_of::<f32>() {
        f64::from(f32::MIN_POSITIVE)
    } else {
        f64::MIN_POSITIVE
    };
    if count != 0 {
        let mut lu = scratch::<f64>(n * n)?;
        let mut pivots = scratch::<usize>(n)?;
        for offset in a.layout.block_offsets(split) {
            read(a, offset, lu.as_mut_slice());
            let singular = lu_factor(lu.as_mut_slice(), n, n, pivots.as_mut_slice()).is_some();
            let mut sign = 1.;
            let mut magnitude = if log { 0. } else { 1. };
            let mut exponent = 0i64;
            for (i, &pivot) in pivots.iter().enumerate() {
                let diagonal = lu[i * n + i];
                if (pivot != i) ^ diagonal.is_sign_negative() {
                    sign = -sign;
                }
                if log {
                    magnitude += diagonal.abs().ln();
                } else {
                    #[cfg(feature = "autograd")]
                    {
                        // A representable cofactor can survive an overflowing
                        // inverse when an individual pivot is subnormal.
                        needs_minors |= diagonal.abs() < normal;
                    }
                    // Keep intermediate products bounded even when the
                    // determinant fits only after later small pivots.
                    let (part, shift) = libm::frexp(diagonal.abs());
                    let (next, additional) = libm::frexp(magnitude * part);
                    magnitude = next;
                    exponent += i64::from(shift) + i64::from(additional);
                }
            }
            if singular {
                sign = 0.;
            }
            if let Some(s) = &mut signs {
                s.write_next(T::from_f64(sign))?;
            } else {
                let shift = exponent.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                magnitude = sign * libm::scalbn(magnitude, shift);
            }
            let value = T::from_f64(magnitude);
            #[cfg(feature = "autograd")]
            {
                needs_minors |=
                    !log && (value.to_f64().abs() < normal || !value.to_f64().is_finite());
            }
            values.write_next(value)?;
        }
    }
    Ok(Determinants {
        values: values.finish()?,
        signs: signs.map(AlignedBufferBuilder::finish).transpose()?,
        #[cfg(feature = "autograd")]
        needs_minors,
    })
}
