//! Real Schur decomposition supplies the primal only. The tensor-level
//! differential uses the eigenvalue equation, independent of QR iteration.
use super::{dimensions, invalid, matrices, max_abs};
use crate::{DType, Result, Tensor, WithDType};
use nalgebra::{DMatrix, DVector, linalg::Schur};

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
    let matrix = a.with_cpu_storage_inner(|data, layout| {
        let values = f64::cpu_storage_ref_as_slice(data)?;
        Ok(DMatrix::from_fn(n, n, |i, j| {
            values[layout.start_offset() + i * layout.stride()[0] + j * layout.stride()[1]] / scale
        }))
    })?;
    let schur = Schur::try_new(matrix.clone(), f64::EPSILON, n.saturating_mul(128))
        .ok_or_else(|| invalid("eig", "Schur iteration did not converge"))?;
    let (q, t) = schur.unpack();
    // Undecoupled 2 x 2 blocks represent complex conjugate pairs.
    if (1..n).any(|i| t[(i, i - 1)] != 0.) {
        return Err(invalid(
            "eig",
            "non-real spectrum requires complex arithmetic",
        ));
    }
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&i, &j| t[(i, i)].total_cmp(&t[(j, j)]));
    let tolerance = eps * n as f64;
    let gap = order
        .windows(2)
        .map(|p| (t[(p[1], p[1])] - t[(p[0], p[0])]).abs())
        .fold(f64::INFINITY, f64::min);
    if gap <= tolerance {
        return Err(invalid(
            "eig",
            "repeated or numerically indistinguishable eigenvalues",
        ));
    }
    let mut vectors = DMatrix::<f64>::zeros(n, n);
    let mut values = Vec::with_capacity(n);
    for (column, j) in order.into_iter().enumerate() {
        let lambda = t[(j, j)];
        let mut y = DVector::<f64>::zeros(n);
        y[j] = 1.;
        for i in (0..j).rev() {
            let dot = (i + 1..=j).map(|k| t[(i, k)] * y[k]).sum::<f64>();
            y[i] = dot / (lambda - t[(i, i)]);
        }
        let mut v = &q * y;
        let length = v.norm();
        if !length.is_finite() || length == 0. || !(lambda * scale).is_finite() {
            return Err(invalid("eig", "nonfinite real eigenpair"));
        }
        if v[v.iamax()] < 0. {
            v /= -length;
        } else {
            v /= length;
        }
        let residual = (&matrix * &v - &v * lambda).norm();
        if !residual.is_finite() || residual > 256. * f64::EPSILON * n as f64 {
            return Err(invalid("eig", "eigenvector residual did not converge"));
        }
        vectors.set_column(column, &v);
        values.push(lambda * scale);
    }
    let inverse = vectors
        .clone()
        .try_inverse()
        .ok_or_else(|| invalid("eig", "defective eigenvector basis"))?;
    // A defective basis can appear to split a repeated root by roundoff.
    // Require the separation to exceed the amplified input uncertainty.
    let uncertainty = 8. * inverse.amax() * tolerance;
    if !uncertainty.is_finite() || uncertainty >= gap.min(1.) {
        return Err(invalid("eig", "ill-conditioned eigenvector basis"));
    }
    // Pack both factors behind one differentiable output. This lets outer
    // transforms reattach the two factors to the same solution graph.
    let data = values
        .into_iter()
        .chain(vectors.transpose().iter().copied())
        .collect::<Vec<_>>();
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
