//! Dense solves, inverses and determinants for F32/F64 matrices.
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
    #[cfg(feature = "nvidia-cuda")]
    if a.device().is_cuda() {
        let n = a.dims()[a.rank() - 1];
        if b.dims()[b.rank() - 2] != n {
            return Err(Error::MatmulShapeMismatch {
                lhs: a.dims().to_vec(),
                rhs: b.dims().to_vec(),
            });
        }
        if a.elem_count() == 0 {
            return b.force_contiguous();
        }
        let solve = || {
            let matrix = a.to_dtype(DType::F64)?.t()?;
            let rhs = b.to_dtype(DType::F64)?.t()?;
            let (Storage::Cuda(lhs), Storage::Cuda(right)) = (matrix.storage(), rhs.storage())
            else {
                return Err(Error::DeviceMismatch);
            };
            let out = lhs.solve_f64(matrix.layout(), right, rhs.layout())?;
            Tensor::from_exact_owned_storage(Storage::Cuda(out), rhs.shape().clone())?
                .t()?
                .contiguous()?
                .to_dtype(a.dtype())
        };
        #[cfg(feature = "autograd")]
        return crate::autograd::no_grad(solve);
        #[cfg(not(feature = "autograd"))]
        return solve();
    }
    finish(
        dense::solve(input::<T>(a, "solve")?, input::<T>(b, "solve")?)?,
        b.shape(),
    )
}

fn determinant<T: LinearFloat + WithDType>(
    a: &Tensor,
    log: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    if a.device().is_cuda() {
        let n = dense::square_size(a.shape(), "det")?;
        let batch = &a.dims()[..a.rank() - 2];
        let count = crate::shape::checked_element_count(batch)?;
        let matrices = a.to_dtype(DType::F64)?.reshape([count, n, n])?;
        #[cfg(feature = "autograd")]
        let matrices = matrices.detach();
        let mut signs = Vec::with_capacity(count);
        let mut results = Vec::with_capacity(count);
        #[cfg(feature = "autograd")]
        let mut singular = false;
        for i in 0..count {
            let matrix = matrices.get(i)?;
            let (order, parity, pivot) = super::decomposition::cuda_pivots(&matrix)?;
            let (sign, value) = if n == 0 || pivot.is_some() {
                #[cfg(feature = "autograd")]
                {
                    singular |= pivot.is_some();
                }
                let sign = if n == 0 { 1f64 } else { 0. };
                let value = if log { sign.ln() } else { sign };
                (
                    Tensor::full(sign, (), a.device())?,
                    Tensor::full(value, (), a.device())?,
                )
            } else {
                let eye = Tensor::eye(n, n, 0, DType::F64, a.device())?;
                let [_, _, u] = super::decomposition::lu_with_order(&matrix, eye, order)?;
                let diagonal = u.diagonal(0, 0, 1)?;
                let sign = diagonal.sign()?.prod_all()?.mul_scalar(parity)?;
                let value = if log {
                    diagonal.abs()?.log()?.sum_all()?
                } else {
                    diagonal.prod_all()?.mul_scalar(parity)?
                };
                (sign, value)
            };
            signs.push(sign);
            results.push(value);
        }
        let collect = |items: &[Tensor]| -> Result<Tensor> {
            if items.is_empty() {
                return Tensor::zeros(batch, a.dtype(), a.device());
            }
            Tensor::stack(&items.iter().collect::<Vec<_>>(), 0)?
                .reshape(batch)?
                .to_dtype(a.dtype())
        };
        let value = collect(&results)?;
        #[cfg(feature = "autograd")]
        let value = value.record_determinant(a, log, singular)?;
        return Ok((value, if log { Some(collect(&signs)?) } else { None }));
    }
    let values = dense::determinants(input::<T>(a, "det")?, log)?;
    let batch = &a.dims()[..a.rank() - 2];
    let value = finish(values.values, batch)?;
    let sign = values.signs.map(|s| finish(s, batch)).transpose()?;
    #[cfg(feature = "autograd")]
    let value = value.record_determinant(a, log, values.needs_minors)?;
    Ok((value, sign))
}
