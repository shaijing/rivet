//! CPU uses LAPACKE DGEEV and CUDA uses shifted QR. The tensor-level
//! differential uses the eigenvalue equation, independent of QR iteration.
use super::{dimensions, invalid, matrices, max_abs};
use crate::{DType, Result, Tensor, WithDType};
use rivet_blas_sys::lapacke::{
    LAPACK_COL_MAJOR, LAPACKE_dgeev, LAPACKE_dgetrf, LAPACKE_dgetri, LapackChar, LapackInt,
};

fn factor(a: &Tensor, eps: f64) -> Result<[Tensor; 2]> {
    let n = a.dims()[0];
    if n == 0 {
        return Ok([a.reshape(0)?, a.clone()]);
    }
    let scale = max_abs(a, "eig")?;
    if n > 1 && scale == 0. {
        return Err(invalid("eig", "repeated eigenvalues"));
    }
    let scale = if scale == 0. { 1. } else { scale };
    if a.device().is_cuda() {
        #[cfg(feature = "autograd")]
        let packed = crate::autograd::no_grad(|| cuda_factor(a, eps, scale))?.record_eig(a)?;
        #[cfg(not(feature = "autograd"))]
        let packed = cuda_factor(a, eps, scale)?;
        return Ok([packed.get(0)?, packed.narrow(0, 1, n)?]);
    }
    let dim = LapackInt::try_from(n).map_err(|_| invalid("eig", "matrix too large for LAPACK"))?;
    let matrix = a.with_cpu_storage_inner(|data, layout| {
        let values = f64::cpu_storage_ref_as_slice(data)?;
        Ok(layout
            .strided_index()
            .map(|i| values[i] / scale)
            .collect::<Vec<_>>())
    })?;
    // DGEEV overwrites its column-major input. Keep the original rows for residuals.
    let mut work = vec![0.; n * n];
    for (i, row) in matrix.chunks_exact(n).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            work[j * n + i] = value;
        }
    }
    let mut real = vec![0.; n];
    let mut imag = vec![0.; n];
    let mut vectors = vec![0.; n * n];
    // SAFETY: Both matrices have n columns of length n, and both eigenvalue
    // arrays have length n. JOBVL=N leaves the left eigenvectors unused.
    let info = unsafe {
        LAPACKE_dgeev(
            LAPACK_COL_MAJOR,
            b'N' as LapackChar,
            b'V' as LapackChar,
            dim,
            work.as_mut_ptr(),
            dim,
            real.as_mut_ptr(),
            imag.as_mut_ptr(),
            std::ptr::null_mut(),
            1,
            vectors.as_mut_ptr(),
            dim,
        )
    };
    if info < 0 {
        return Err(invalid("eig", "LAPACKE_dgeev failed"));
    }
    if info > 0 {
        return Err(invalid("eig", "Schur iteration did not converge"));
    }
    if imag.iter().any(|&x| x != 0.) {
        return Err(invalid(
            "eig",
            "non-real spectrum requires complex arithmetic",
        ));
    }
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&i, &j| real[i].total_cmp(&real[j]));
    let tolerance = eps * n as f64;
    let gap = order
        .windows(2)
        .map(|p| (real[p[1]] - real[p[0]]).abs())
        .fold(f64::INFINITY, f64::min);
    if gap <= tolerance {
        return Err(invalid(
            "eig",
            "repeated or numerically indistinguishable eigenvalues",
        ));
    }
    // Pack sorted values and row-major vectors behind one differentiable output.
    let mut data = vec![0.; n + n * n];
    for (column, j) in order.into_iter().enumerate() {
        let lambda = real[j];
        data[column] = lambda * scale;
        // DGEEV returns unit vectors. Choose the first largest entry to fix the sign.
        let v = &vectors[j * n..(j + 1) * n];
        let pivot = v
            .iter()
            .copied()
            .fold(0_f64, |p, x| if x.abs() > p.abs() { x } else { p });
        if pivot == 0. || !data[column].is_finite() {
            return Err(invalid("eig", "nonfinite real eigenpair"));
        }
        let mut residual_sq = 0.;
        for (i, row) in matrix.chunks_exact(n).enumerate() {
            let dot = row.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
            residual_sq += (dot - lambda * v[i]).powi(2);
            data[n + i * n + column] = pivot.signum() * v[i];
        }
        let residual = residual_sq.sqrt();
        if !residual.is_finite() || residual > 256. * f64::EPSILON * n as f64 {
            return Err(invalid("eig", "eigenvector residual did not converge"));
        }
    }
    // Column permutations and sign changes preserve the maximum absolute
    // entry of the inverse, so reuse DGEEV's column-major buffer.
    let mut pivots = vec![0; n];
    // SAFETY: vectors has n*n entries and pivots has n. DGETRI consumes
    // the factors and pivots only after a successful DGETRF.
    unsafe {
        if LAPACKE_dgetrf(
            LAPACK_COL_MAJOR,
            dim,
            dim,
            vectors.as_mut_ptr(),
            dim,
            pivots.as_mut_ptr(),
        ) != 0
            || LAPACKE_dgetri(
                LAPACK_COL_MAJOR,
                dim,
                vectors.as_mut_ptr(),
                dim,
                pivots.as_ptr(),
            ) != 0
        {
            return Err(invalid("eig", "defective eigenvector basis"));
        }
    }
    let inverse_max = vectors.into_iter().map(f64::abs).fold(0., f64::max);
    // A defective basis can appear to split a repeated root by roundoff.
    // Require the separation to exceed the amplified input uncertainty.
    let uncertainty = 8. * inverse_max * tolerance;
    if !uncertainty.is_finite() || uncertainty >= gap.min(1.) {
        return Err(invalid("eig", "ill-conditioned eigenvector basis"));
    }
    let packed = Tensor::from_vec(data, [n + 1, n], a.device())?;
    #[cfg(feature = "autograd")]
    let packed = packed.record_eig(a)?;
    Ok([packed.get(0)?, packed.narrow(0, 1, n)?])
}

impl Tensor {
    /// Ascending distinct real eigenvalues and unit-length right eigenvectors
    /// of square matrices. The largest-magnitude entry of each column is
    /// positive. Only a locally stable sign and a simple real spectrum are
    /// differentiable. Rejects complex pairs and defective bases.
    pub fn eig(&self) -> Result<(Self, Self)> {
        let (n, _) = dimensions(self, "eig", true)?;
        let eps = if self.dtype() == DType::F32 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        let [w, v] = matrices(self, [&[n], &[n, n]], |a| factor(a, eps))?;
        Ok((w, v))
    }
}

// Orthogonal similarity iterations on the active leading block. Accumulate
// the Schur vectors on device and read only scalars for shifts and convergence.
fn cuda_factor(a: &Tensor, eps: f64, scale: f64) -> Result<Tensor> {
    let n = a.dims()[0];
    let eye = Tensor::eye(n, n, 0, DType::F64, a.device())?;
    let normalized = a.div_scalar(scale)?;
    let mut form = normalized.clone();
    let mut basis = eye.clone();
    let scalar = |v: Tensor| v.cpu()?.to_scalar::<f64>();
    let tol = 32. * n as f64 * f64::EPSILON;
    for active in (2..=n).rev() {
        let last = active - 1;
        let mut converged = false;
        for iteration in 0..128 {
            let block = form.narrow(0, 0, active)?.narrow(1, 0, active)?;
            let row = block.get(last)?;
            if max_abs(&row.narrow(0, 0, last)?, "eig")? <= tol {
                converged = true;
                break;
            }
            let a11 = scalar(block.get(last - 1)?.get(last - 1)?)?;
            let a12 = scalar(block.get(last - 1)?.get(last)?)?;
            let a21 = scalar(row.get(last - 1)?)?;
            let a22 = scalar(row.get(last)?)?;
            let center = (a11 + a22) * 0.5;
            let delta = (a11 - a22) * 0.5;
            let discriminant = delta * delta + a12 * a21;
            if active == 2 && discriminant < 0. {
                return Err(invalid(
                    "eig",
                    "non-real spectrum requires complex arithmetic",
                ));
            }
            let shift = if iteration % 12 == 11 {
                a22 + a21.abs()
            } else if discriminant >= 0. {
                center + discriminant.sqrt().copysign(a22 - center)
            } else {
                a22
            };
            // Avoid an exactly singular shifted matrix when the trailing
            // pair already contains an exact eigenvalue.
            let id = eye.narrow(0, 0, active)?.narrow(1, 0, active)?;
            let mut rotation = None;
            for perturbation in [0., 1e-12, -1e-9, 1e-6] {
                let shifted = block.sub(&id.mul_scalar(shift + perturbation)?)?;
                match shifted.qr() {
                    Ok((q, _)) => {
                        rotation = Some(q);
                        break;
                    }
                    Err(crate::Error::InvalidArgument { op: "qr", .. }) => continue,
                    Err(e) => return Err(e),
                }
            }
            let q = rotation.ok_or(invalid("eig", "shifted QR factorization failed"))?;
            let q = if active < n {
                Tensor::cat(
                    &[
                        &q.pad_with_zeros(1, 0, n - active)?,
                        &eye.narrow(0, active, n - active)?,
                    ],
                    0,
                )?
            } else {
                q
            };
            form = q.t()?.matmul(&form)?.matmul(&q)?;
            basis = basis.matmul(&q)?;
        }
        if !converged {
            return Err(invalid("eig", "Schur iteration did not converge"));
        }
    }
    let diagonal = form.diagonal(0, 0, 1)?;
    let order = diagonal.argsort(0, false)?.cpu()?.to_vec::<i64>()?;
    let mut columns = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    let mut previous = None;
    let mut min_gap = f64::INFINITY;
    for j in order {
        let j = j as usize;
        let lambda = diagonal.get(j)?;
        let key = scalar(lambda.clone())?;
        if let Some(prev) = previous {
            min_gap = min_gap.min(key - prev);
        }
        previous = Some(key);
        if min_gap <= eps * n as f64 {
            return Err(invalid("eig", "repeated eigenvalues"));
        }
        let v = if j == 0 {
            basis.get_on_dim(1, 0)?
        } else {
            let block = form.narrow(0, 0, j)?.narrow(1, 0, j)?;
            let shifted = block.sub(&eye.narrow(0, 0, j)?.narrow(1, 0, j)?.mul_scalar(key)?)?;
            let right = form.get_on_dim(1, j)?.narrow(0, 0, j)?.neg()?;
            let coeff = shifted.triangular_solve(&right, true, false)?;
            basis
                .narrow(1, 0, j)?
                .mv(&coeff)?
                .add(&basis.get_on_dim(1, j)?)?
        };
        let v = v.broadcast_div(&v.norm()?)?;
        let v = if scalar(v.get(v.argmax_abs()?)?)? < 0. {
            v.neg()?
        } else {
            v
        };
        if max_abs(&normalized.mv(&v)?.sub(&v.mul_scalar(key)?)?, "eig")?
            > 256. * n as f64 * f64::EPSILON
        {
            return Err(invalid("eig", "eigenvector residual did not converge"));
        }
        columns.push(v);
        values.push(lambda.mul_scalar(scale)?);
    }
    let vectors = Tensor::stack(&columns.iter().collect::<Vec<_>>(), 1)?;
    if min_gap <= 8. * eps * n as f64 * max_abs(&vectors.inverse()?, "eig")? {
        return Err(invalid("eig", "defective eigenvector basis"));
    }
    let values = Tensor::stack(&values.iter().collect::<Vec<_>>(), 0)?;
    Tensor::cat(&[&values.unsqueeze(0)?, &vectors], 0)
}
