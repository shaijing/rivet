//! One-sided cyclic Jacobi for the thin SVD and symmetric similarity
//! rotations for eigh. Rotate pairs of columns, never form A^T A. All
//! continuous arithmetic is visible to the enclosing tensor transform.
use super::{dimensions, invalid, matrices, max_abs};
use crate::{DType, Result, Tensor, WithDType};

fn scalar(t: &Tensor) -> Result<f64> {
    if t.device().is_cuda() {
        #[cfg(feature = "autograd")]
        let t = t.detach();
        let value = t.cpu()?.to_scalar::<f64>()?;
        return if value.is_finite() {
            Ok(value)
        } else {
            Err(invalid("jacobi", "nonfinite rotation or residual"))
        };
    }
    t.with_cpu_storage_inner(|storage, layout| {
        let n = f64::cpu_storage_ref_as_slice(storage)?[layout.start_offset()];
        if !n.is_finite() {
            return Err(invalid("jacobi", "nonfinite rotation or residual"));
        }
        Ok(n)
    })
}

pub(super) fn tracking(t: &Tensor) -> bool {
    #[cfg(feature = "autograd")]
    {
        t.requires_grad() && crate::autograd::is_grad_enabled()
    }
    #[cfg(not(feature = "autograd"))]
    {
        let _ = t;
        false
    }
}

fn rotate(columns: &mut [Tensor], i: usize, j: usize, c: &Tensor, s: &Tensor) -> Result<()> {
    let a = columns[i]
        .broadcast_mul(c)?
        .sub(&columns[j].broadcast_mul(s)?)?;
    let b = columns[i]
        .broadcast_mul(s)?
        .add(&columns[j].broadcast_mul(c)?)?;
    columns[i] = a;
    columns[j] = b;
    Ok(())
}

struct Column {
    value: Tensor,
    key: f64,
    image: Tensor,
    basis: Tensor,
}

// B = A V. Each rotation diagonalizes one 2-by-2 block of VᵀB for
// symmetric input or of BᵀB for the one-sided factorization.
fn jacobi(a: &Tensor, symmetric: bool, epsilon: f64) -> Result<(Vec<Column>, f64)> {
    let n = a.dims()[1];
    // A binary scale avoids rounding away part of a tiny spectral gap.
    let magnitude = max_abs(a, "jacobi")?;
    let scale = if magnitude == 0. {
        1.
    } else {
        2f64.powi(magnitude.log2().floor().clamp(-1022., 1023.) as i32)
    };
    let normalized = a.div_scalar(scale)?;
    let identity = Tensor::eye(n, n, 0, a.dtype(), a.device())?;
    let mut b = (0..n)
        .map(|j| normalized.get_on_dim(1, j))
        .collect::<Result<Vec<_>>>()?;
    let mut v = (0..n)
        .map(|j| identity.get(j))
        .collect::<Result<Vec<_>>>()?;
    let active = tracking(a);
    let tolerance = 32. * f64::EPSILON * n as f64;
    let mut converged = n < 2;
    for _ in 0..64 {
        if converged {
            break;
        }
        converged = true;
        for i in 0..n {
            for j in i + 1..n {
                let left = if symmetric { &v } else { &b };
                let cross = left[i].dot(&b[j])?;
                let x = left[i].dot(&b[i])?;
                let y = left[j].dot(&b[j])?;
                let off = scalar(&cross)?.abs();
                let bound = if symmetric {
                    tolerance
                } else {
                    tolerance * (scalar(&x)?.sqrt() * scalar(&y)?.sqrt()).max(f64::EPSILON)
                };
                if off > bound {
                    converged = false;
                }
                // A residual below tolerance can still imply a large angle
                // near a repeated eigenvalue. Only exact zero can skip a
                // rotation, and its differential still matters on a tape.
                if !active && off == 0. {
                    continue;
                }
                let delta = y.sub(&x)?;
                let gap = scalar(&delta)?;
                if gap == 0. && off == 0. {
                    continue;
                }
                let twice = cross.mul_scalar(2f64)?;
                let radius = delta.hypot(&twice)?;
                let denom = if gap < 0. {
                    delta.sub(&radius)?
                } else {
                    delta.add(&radius)?
                };
                let tangent = twice.div(&denom)?;
                let c = tangent.square()?.add_scalar(1f64)?.sqrt()?.recip()?;
                let s = tangent.mul(&c)?;
                rotate(&mut b, i, j, &c, &s)?;
                rotate(&mut v, i, j, &c, &s)?;
            }
        }
    }
    if !converged {
        return Err(invalid("jacobi", "matrix decomposition did not converge"));
    }
    let mut columns = Vec::with_capacity(n);
    for (image, basis) in b.into_iter().zip(v) {
        let value = if symmetric {
            basis.dot(&image)?
        } else {
            image.norm()?
        };
        let key = scalar(&value)?;
        columns.push(Column {
            value: value.mul_scalar(scale)?,
            key,
            image,
            basis,
        });
    }
    columns.sort_by(|a, b| {
        if symmetric {
            a.key.total_cmp(&b.key)
        } else {
            b.key.total_cmp(&a.key)
        }
    });
    let largest = columns.iter().fold(0f64, |m, c| m.max(c.key.abs()));
    let threshold = epsilon * a.dims()[0].max(n) as f64 * largest;
    if active {
        if !symmetric && columns.iter().any(|c| c.key <= threshold) {
            return Err(invalid(
                "svd",
                "singular vectors require full numerical rank",
            ));
        }
        if columns
            .windows(2)
            .any(|w| (w[1].key - w[0].key).abs() <= threshold)
        {
            return Err(invalid(
                if symmetric { "eigh" } else { "svd" },
                "repeated or numerically indistinguishable spectrum",
            ));
        }
    }
    Ok((columns, threshold))
}

fn negative_pivot(v: &Tensor) -> Result<bool> {
    let index = v.argmax_abs()?;
    Ok(scalar(&v.get(index)?)? < 0.)
}

fn stack(xs: &[Tensor], axis: usize) -> Result<Tensor> {
    Tensor::stack(&xs.iter().collect::<Vec<_>>(), axis)
}

fn eigh_one(a: &Tensor, upper: bool, eps: f64) -> Result<[Tensor; 2]> {
    if a.dims()[0] == 0 {
        return Ok([a.reshape(0)?, a.clone()]);
    }
    let symmetric = if upper {
        a.triu(0)?.add(&a.triu(1)?.t()?)?
    } else {
        a.tril(0)?.add(&a.tril(-1)?.t()?)?
    };
    let (columns, _) = jacobi(&symmetric, true, eps)?;
    let mut w = Vec::new();
    let mut q = Vec::new();
    for c in columns {
        w.push(c.value);
        q.push(if negative_pivot(&c.basis)? {
            c.basis.neg()?
        } else {
            c.basis
        });
    }
    Ok([stack(&w, 0)?, stack(&q, 1)?])
}

// Complete the untracked left null space deterministically. A coordinate
// with a large orthogonal projection avoids normalizing roundoff.
fn complement(previous: &[Tensor], vector: &Tensor) -> Result<Tensor> {
    let n = vector.dims()[0];
    let basis = if previous.is_empty() {
        None
    } else {
        Some(stack(previous, 1)?)
    };
    for i in 0..n {
        let mut x = Tensor::eye(1, n, i as isize, DType::F64, vector.device())?.squeeze(0)?;
        if let Some(q) = &basis {
            for _ in 0..2 {
                x = x.sub(&q.mv(&q.t()?.mv(&x)?)?)?;
            }
        }
        let length = x.norm()?;
        if scalar(&length)? > 0.5 / (n as f64).sqrt() {
            return x.broadcast_div(&length);
        }
    }
    Err(invalid("svd", "could not complete the null space"))
}

fn svd_one(a: &Tensor, eps: f64) -> Result<[Tensor; 3]> {
    let (m, n) = (a.dims()[0], a.dims()[1]);
    let k = m.min(n);
    if k == 0 {
        return Ok([a.reshape([m, k])?, a.reshape(k)?, a.reshape([k, n])?]);
    }
    let wide = m < n;
    let tall = if wide { a.t()? } else { a.clone() };
    let (columns, threshold) = jacobi(&tall, false, eps)?;
    let mut left = Vec::new();
    let mut singular = Vec::new();
    let mut right = Vec::new();
    for c in columns {
        let mut u = if c.key <= threshold {
            complement(&left, &c.image)?
        } else {
            c.image.broadcast_div(&c.image.norm()?)?
        };
        let mut v = c.basis;
        if negative_pivot(if wide { &v } else { &u })? {
            u = u.neg()?;
            v = v.neg()?;
        }
        left.push(u);
        singular.push(c.value);
        right.push(v);
    }
    if wide {
        std::mem::swap(&mut left, &mut right);
    }
    Ok([stack(&left, 1)?, stack(&singular, 0)?, stack(&right, 0)?])
}

fn epsilon(a: &Tensor) -> f64 {
    if a.dtype() == DType::F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    }
}

impl Tensor {
    /// Ascending eigenvalues and column eigenvectors of a real symmetric
    /// matrix, reading only the selected triangle. The largest-magnitude
    /// component of each eigenvector is positive. Differentiation requires
    /// numerically separated eigenvalues and a locally stable sign choice.
    pub fn eigh(&self, upper: bool) -> Result<(Self, Self)> {
        let (n, _) = dimensions(self, "eigh", true)?;
        let [w, q] = matrices(self, [&[n], &[n, n]], |a| eigh_one(a, upper, epsilon(self)))?;
        Ok((w, q))
    }

    /// Ordered symmetric eigenvalues. Repeated values are rejected in AD.
    pub fn eigvalsh(&self, upper: bool) -> Result<Self> {
        Ok(self.eigh(upper)?.0)
    }

    /// Thin real SVD, A = U diag(S) Vh. Singular values are descending.
    /// The largest-magnitude entry of each U column is positive. AD requires
    /// full numerical rank, separated singular values and stable signs.
    pub fn svd(&self) -> Result<(Self, Self, Self)> {
        let (m, n) = dimensions(self, "svd", false)?;
        let k = m.min(n);
        let [u, s, vh] = matrices(self, [&[m, k], &[k], &[k, n]], |a| {
            svd_one(a, epsilon(self))
        })?;
        Ok((u, s, vh))
    }

    /// Descending singular values, with the same AD domain as [Self::svd].
    pub fn svdvals(&self) -> Result<Self> {
        Ok(self.svd()?.1)
    }
}

pub(super) fn pseudoinverse(a: &Tensor) -> Result<Tensor> {
    let [.., m, n] = *a.dims() else {
        unreachable!("validated matrix")
    };
    let eps = epsilon(a);
    let [inverse] = matrices(a, [&[n, m]], |t| {
        let [u, s, vh] = svd_one(t, eps)?;
        let cutoff = max_abs(&s, "pinv")? * (m.max(n) as f64 * eps);
        let keep = s.gt_scalar(cutoff)?;
        let weights = keep.where_cond(&s, &s.ones_like()?)?.recip()?;
        let weights = keep.where_cond(&weights, &s.zeros_like()?)?;
        Ok([vh.t()?.broadcast_mul(&weights)?.matmul(&u.t()?)?])
    })?;
    Ok(inverse)
}
