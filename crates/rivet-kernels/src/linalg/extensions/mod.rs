//! Additional typed kernels; inputs are borrowed and outputs stay aligned.

use crate::linalg::*;

mod scalar;
pub(crate) trait ExtendedFloat: LinearFloat {
    fn native_solve_matrix(
        output: &mut [Self],
        a: Input<'_, Self>,
        rows: usize,
        cols: usize,
        options: TriangularOptions,
    ) -> bool;
    fn native_rank(
        output: &mut [Self],
        a: Input<'_, Self>,
        b: Option<Input<'_, Self>>,
        kind: RankUpdate,
        transpose: bool,
        alpha: Self,
    ) -> bool;

    fn native_axpby(output: &mut [Self], x: Input<'_, Self>, alpha: Self, beta: Self) -> bool;
    fn native_copy(output: &mut [Self], x: Input<'_, Self>, transpose: bool, alpha: Self) -> bool;

    fn native_rotate(x: &mut [Self], y: &mut [Self], c: Self, s: Self) -> bool;
    fn native_swap(x: &mut [Self], y: &mut [Self]) -> bool;
}

pub(super) fn vector<T: Copy>(x: Input<'_, T>) -> Option<(CBlasInt, CBlasInt)> {
    let n = x.layout.checked_elem_count().ok()?;
    if n == 0 {
        return None;
    }
    let inc = if x.layout.is_contiguous() || n <= 1 {
        1
    } else if x.layout.dims().len() == 1 {
        x.layout.stride()[0]
    } else {
        return None;
    };
    if inc == 0 {
        return None;
    }
    Some((CBlasInt::try_from(n).ok()?, CBlasInt::try_from(inc).ok()?))
}

fn mismatch<T>(a: Input<'_, T>, dims: &[usize]) -> Error {
    Error::ShapeMismatchBinary {
        lhs: a.layout.dims().to_vec(),
        rhs: dims.to_vec(),
    }
}

fn mirror<T: Copy>(out: &mut [T], n: usize) {
    for row in 0..n {
        for col in 0..row {
            out[row * n + col] = out[col * n + row];
        }
    }
}

fn rank_dimensions<T: ExtendedFloat>(
    dims: &[usize],
    a: Input<'_, T>,
    b: Option<Input<'_, T>>,
    options: RankOptions,
) -> Result<(usize, usize, usize)> {
    let RankOptions {
        kind, transpose, ..
    } = options;
    if matches!(kind, RankUpdate::Two | RankUpdate::TwoK) != b.is_some() {
        return Err(Error::InvalidRankOperands);
    }
    let (n, k) = match kind {
        RankUpdate::One | RankUpdate::Two => {
            let [n] = *a.layout.dims() else {
                return Err(Error::InvalidRank {
                    expected: 1,
                    actual: a.layout.dims().len(),
                });
            };
            if let Some(b) = b
                && b.layout.dims() != [n]
            {
                return Err(mismatch(b, &[n]));
            }
            (n, 1)
        }
        RankUpdate::Gram | RankUpdate::TwoK => {
            let [rows, cols] = *a.layout.dims() else {
                return Err(Error::InvalidRank {
                    expected: 2,
                    actual: a.layout.dims().len(),
                });
            };
            if let Some(b) = b
                && b.layout.dims() != [rows, cols]
            {
                return Err(mismatch(b, &[rows, cols]));
            }
            if transpose {
                (cols, rows)
            } else {
                (rows, cols)
            }
        }
    };
    if dims != [n, n] {
        return Err(Error::ShapeMismatchBinary {
            lhs: dims.to_vec(),
            rhs: vec![n, n],
        });
    }
    let len = n.checked_mul(n).ok_or(Error::StorageOutOfBounds)?;
    Ok((n, k, len))
}

pub(crate) fn rank_update_into<T: ExtendedFloat>(
    out: &mut [T],
    dims: &[usize],
    a: Input<'_, T>,
    b: Option<Input<'_, T>>,
    options: RankOptions,
) -> Result<()> {
    let (n, k, len) = rank_dimensions(dims, a, b, options)?;
    if out.len() != len {
        return Err(Error::StorageOutOfBounds);
    }
    let beta = T::from_f64(options.beta);
    let upper = options.upper;
    if beta == T::from_f64(0.0) {
        out.fill(T::from_f64(0.0));
    }
    // Read only the caller's chosen triangle, including when the other half
    // contains NaNs. beta=0 ignores all seed values.
    if beta != T::from_f64(0.0) {
        for row in 0..n {
            for col in row..n {
                out[row * n + col] = beta
                    * if upper {
                        out[row * n + col]
                    } else {
                        out[col * n + row]
                    };
            }
        }
    }
    mirror(out, n);
    rank_accumulate(out, a, b, options, n, k)
}

fn rank_accumulate<T: ExtendedFloat>(
    out: &mut [T],
    a: Input<'_, T>,
    b: Option<Input<'_, T>>,
    options: RankOptions,
    n: usize,
    k: usize,
) -> Result<()> {
    let RankOptions {
        kind,
        transpose,
        alpha,
        ..
    } = options;
    let alpha = T::from_f64(alpha);
    if n == 0 || k == 0 || alpha == T::from_f64(0.0) {
        return Ok(());
    }
    if T::native_rank(out, a, b, kind, transpose, alpha) {
        mirror(out, n);
        return Ok(());
    }
    match kind {
        RankUpdate::One | RankUpdate::Two => {
            for row in 0..n {
                for col in row..n {
                    let ar = a.values[a.layout.start_offset() + row * a.layout.stride()[0]];
                    let ac = a.values[a.layout.start_offset() + col * a.layout.stride()[0]];
                    let product = if let Some(b) = b {
                        let br = b.values[b.layout.start_offset() + row * b.layout.stride()[0]];
                        let bc = b.values[b.layout.start_offset() + col * b.layout.stride()[0]];
                        ar * bc + br * ac
                    } else {
                        ar * ac
                    };
                    let index = row * n + col;
                    out[index] = out[index] + alpha * product;
                }
            }
        }
        RankUpdate::Gram | RankUpdate::TwoK => {
            let other = b.unwrap_or(a);
            let at = Layout::transposed(a.layout)?;
            let bt = Layout::transposed(other.layout)?;
            let (lhs, rhs) = if transpose {
                (Input::new(a.values, at.as_ref())?, other)
            } else {
                (a, Input::new(other.values, bt.as_ref())?)
            };
            multiply(
                &Product {
                    lhs,
                    rhs,
                    m: n,
                    n,
                    k,
                },
                out,
                alpha,
            )?;
            if matches!(kind, RankUpdate::TwoK) {
                let (lhs, rhs) = if transpose {
                    (Input::new(other.values, bt.as_ref())?, a)
                } else {
                    (other, Input::new(a.values, at.as_ref())?)
                };
                multiply(
                    &Product {
                        lhs,
                        rhs,
                        m: n,
                        n,
                        k,
                    },
                    out,
                    alpha,
                )?;
            }
        }
    }
    mirror(out, n);
    Ok(())
}

pub(crate) fn matmul_into<T: LinearFloat>(
    out: &mut [T],
    dims: &[usize],
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let ([m, k], [rk, n]) = (lhs.layout.dims(), rhs.layout.dims()) else {
        return Err(Error::MatmulShapeMismatch {
            lhs: lhs.layout.dims().to_vec(),
            rhs: rhs.layout.dims().to_vec(),
        });
    };
    if k != rk || dims != [*m, *n] {
        return Err(Error::MatmulShapeMismatch {
            lhs: lhs.layout.dims().to_vec(),
            rhs: rhs.layout.dims().to_vec(),
        });
    }
    let expected = m.checked_mul(*n).ok_or(Error::StorageOutOfBounds)?;
    if out.len() != expected {
        return Err(Error::StorageOutOfBounds);
    }
    multiply_scaled(
        &Product {
            lhs,
            rhs,
            m: *m,
            n: *n,
            k: *k,
        },
        out,
        T::from_f64(alpha),
        T::from_f64(beta),
    )
}

pub(crate) fn outer_into<T: LinearFloat>(
    out: &mut [T],
    dims: &[usize],
    x: Input<'_, T>,
    y: Input<'_, T>,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    let [m] = x.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: x.layout.dims().len(),
        });
    };
    let [n] = y.layout.dims() else {
        return Err(Error::InvalidRank {
            expected: 1,
            actual: y.layout.dims().len(),
        });
    };
    if dims != [*m, *n] {
        return Err(mismatch(x, dims));
    }
    if out.len() != m.checked_mul(*n).ok_or(Error::StorageOutOfBounds)? {
        return Err(Error::StorageOutOfBounds);
    }
    scale(out, beta);
    let alpha = T::from_f64(alpha);
    if out.is_empty() || alpha == T::from_f64(0.0) {
        return Ok(());
    }
    if T::native_outer(x, y, out, alpha) {
        return Ok(());
    }
    for r in 0..*m {
        let v = alpha * x.values[x.layout.start_offset() + r * x.layout.stride()[0]];
        for c in 0..*n {
            let index = r * n + c;
            out[index] =
                out[index] + v * y.values[y.layout.start_offset() + c * y.layout.stride()[0]];
        }
    }
    Ok(())
}

pub(crate) fn axpby<T: ExtendedFloat>(out: &mut [T], x: Input<'_, T>, alpha: f64, beta: f64) {
    let (alpha, beta) = (T::from_f64(alpha), T::from_f64(beta));
    if out.is_empty() {
        return;
    }
    if alpha == T::from_f64(0.0) {
        scale(out, beta.to_f64());
        return;
    }
    // Standardize zero-beta behavior even for providers that read y anyway.
    if beta == T::from_f64(0.0) {
        out.fill(T::from_f64(0.0));
    }
    if T::native_axpby(out, x, alpha, beta) {
        return;
    }
    for (dst, i) in out.iter_mut().zip(x.layout.strided_index()) {
        *dst = if beta == T::from_f64(0.0) {
            alpha * x.values[i]
        } else {
            alpha * x.values[i] + beta * *dst
        };
    }
}

pub(crate) fn copy_into<T: ExtendedFloat>(
    out: &mut [T],
    x: Input<'_, T>,
    transpose: bool,
    alpha: f64,
) {
    let alpha = T::from_f64(alpha);
    if out.is_empty() {
        return;
    }
    if alpha == T::from_f64(0.0) {
        out.fill(T::from_f64(0.0));
        return;
    }
    if T::native_copy(out, x, transpose, alpha) {
        return;
    }
    if transpose {
        let [rows, cols] = *x.layout.dims() else {
            unreachable!("validated matrix");
        };
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = alpha * x.read(r, c);
            }
        }
    } else {
        for (dst, i) in out.iter_mut().zip(x.layout.strided_index()) {
            *dst = alpha * x.values[i];
        }
    }
}

pub(crate) fn rotate<T: ExtendedFloat>(x: &mut [T], y: &mut [T], c: f64, s: f64) {
    if x.is_empty() {
        return;
    }
    let (c, s) = (T::from_f64(c), T::from_f64(s));
    if s == T::from_f64(0.0) {
        scale(x, c.to_f64());
        scale(y, c.to_f64());
        return;
    }
    if c == T::from_f64(0.0) {
        for (x, y) in x.iter_mut().zip(y) {
            let old = *x;
            *x = s * *y;
            *y = (T::from_f64(0.0) - s) * old;
        }
        return;
    }
    if T::native_rotate(x, y, c, s) {
        return;
    }
    for (x, y) in x.iter_mut().zip(y) {
        let old = *x;
        *x = c * old + s * *y;
        *y = c * *y - s * old;
    }
}

pub(crate) fn swap<T: ExtendedFloat>(x: &mut [T], y: &mut [T]) {
    if x.is_empty() {
        return;
    }
    if T::native_swap(x, y) {
        return;
    }
    x.swap_with_slice(y);
}

pub fn givens(a: f64, b: f64) -> (f64, f64, f64) {
    if a == 0.0 && b == 0.0 {
        return (1.0, 0.0, 0.0);
    }
    if a.is_finite() && b.is_finite() {
        let (mut r, mut z, mut c, mut s) = (a, b, 0.0, 0.0);
        crate::lapack::init_openblas();
        // SAFETY: ROTG receives four distinct initialized scalar objects.
        unsafe { cblas_drotg(&mut r, &mut z, &mut c, &mut s) };
        if c.is_finite() && s.is_finite() && (c * c + s * s - 1.0).abs() < 1e-12 {
            return (c, s, r);
        }
    }
    let scale = a.abs().max(b.abs());
    let (u, v) = (a / scale, b / scale);
    let sign = if a.abs() > b.abs() {
        a.signum()
    } else {
        b.signum()
    };
    let norm = u.hypot(v) * sign;
    (u / norm, v / norm, scale * norm)
}
