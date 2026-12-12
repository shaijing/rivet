//! LAPACKE DGEEV supplies the primal only. The tensor-level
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
