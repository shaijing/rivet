//! Dense solves, inverses and determinants for CPU F32/F64 matrices.
use super::{extensions::broadcast_matrix_inputs, *};
use crate::cpu_backend::linalg::dense;

impl Tensor {
    /// Solve AX=B. A one-dimensional B is a vector. For batches of vectors
    /// use [Self::solve_with_options] with vector=true.
    pub fn solve(&self, rhs: &Self) -> Result<Self> {
        self.solve_with_options(rhs, false, rhs.rank() == 1)
    }

    /// Solve op(A)X=B with partial pivoting and broadcasting of batch axes.
    /// A has shape [...,n,n], B has shape [...,n,k] or [...,n] for a vector.
    pub fn solve_with_options(&self, rhs: &Self, transpose: bool, vector: bool) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        dense::square_size(self.shape(), "solve")?;
        let matrix = if transpose { self.t()? } else { self.clone() };
        let rhs = if vector {
            rhs.unsqueeze(rhs.rank())?
        } else {
            rhs.clone()
        };
        let (a, b) = broadcast_matrix_inputs(&matrix, &rhs)?;
        let output = dispatch!(self, "solve", solve, &a, &b)?;
        #[cfg(feature = "autograd")]
        let output = output.record_linear_solve(&a, &b, None)?;
        if vector {
            output.squeeze(output.rank() - 1)
        } else {
            Ok(output)
        }
    }

    /// Invert each square matrix by solving against the identity.
    pub fn inverse(&self) -> Result<Self> {
        let n = dense::square_size(self.shape(), "inverse")?;
        if !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "inverse",
                dtype: self.dtype(),
            });
        }
        if self.elem_count() == 0 {
            return self.copy_to(self.device());
        }
        self.solve(&Self::eye(n, n, 0, self.dtype(), self.device())?)
    }

    /// Determinants over the last two axes. Derivatives at singular matrices
    /// are computed from signed minors instead of an inverse.
    pub fn det(&self) -> Result<Self> {
        let (value, _) = dispatch!(self, "det", determinant, self, false)?;
        Ok(value)
    }

    /// Return (sign, log(abs(det))). A singular matrix returns (0,-inf).
    /// Sign is discrete and log-absolute gradients require invertible inputs.
    pub fn slogdet(&self) -> Result<(Self, Self)> {
        let (value, sign) = dispatch!(self, "slogdet", determinant, self, true)?;
        Ok((sign.expect("requested sign"), value))
    }
}

fn solve<T: LinearFloat + WithDType>(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    finish(
        dense::solve(input::<T>(a, "solve")?, input::<T>(b, "solve")?)?,
        b.shape(),
    )
}

fn determinant<T: LinearFloat + WithDType>(
    a: &Tensor,
    log: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let values = dense::determinants(input::<T>(a, "det")?, log)?;
    let batch = &a.dims()[..a.rank() - 2];
    let value = finish(values.values, batch)?;
    let sign = values.signs.map(|s| finish(s, batch)).transpose()?;
    #[cfg(feature = "autograd")]
    let value = value.record_determinant(a, log, values.needs_minors)?;
    Ok((value, sign))
}
