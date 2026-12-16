use crate::tensor::storage::linalg::{dispatch, dispatch_exclusive};
use crate::tensor::{ExclusiveTensor, Tensor, Tensor_, TensorId};
use crate::{Error, Result};
use std::sync::Arc;

crate::tensor::ops::define_ops! { Linalg;
    NormL1 => Tensor::norm_l1, F32F64, Kernel, Fixed(1) -> Tensor [] => reduce;
    Outer => Tensor::outer, F32F64, Kernel, Fixed(2) -> Tensor [] => matrix;
    Addmm => Tensor::addmm, F32F64, Kernel, Fixed(3) -> Tensor [alpha, beta] => matrix;
    Addmv => Tensor::addmv, F32F64, Kernel, Fixed(3) -> Tensor [alpha, beta] => matrix;
    Addr => Tensor::addr, F32F64, Kernel, Fixed(3) -> Tensor [alpha, beta] => matrix;
    Gram => Tensor::gram, F32F64, Kernel, Fixed(1) -> Tensor [transpose] => matrix;
    SymmetricMatmul => Tensor::symmetric_matmul, F32F64, Kernel, Fixed(2) -> Tensor [upper] => matrix;
    SymmetricMv => Tensor::symmetric_mv, F32F64, Kernel, Fixed(2) -> Tensor [upper] => matrix;
    TriangularSolve => Tensor::triangular_solve, F32F64, Kernel, Fixed(2) -> Tensor [upper, unit_diagonal] => matrix;
    Axpy => ExclusiveTensor::axpy, F32F64, InPlace, Fixed(2) -> Unit [alpha] => no_tensor;
    Scale => ExclusiveTensor::scale, F32F64, InPlace, Fixed(1) -> Unit [alpha] => no_tensor;
    SymmetricRank1Update => Tensor::symmetric_rank1_update, F32F64, Kernel, Fixed(2) -> Tensor [alpha, beta, upper] => matrix;
    SymmetricRank2Update => Tensor::symmetric_rank2_update, F32F64, Kernel, Fixed(3) -> Tensor [alpha, beta, upper] => matrix;
    GramUpdate => Tensor::gram_update, F32F64, Kernel, Fixed(2) -> Tensor [transpose, alpha, beta, upper] => matrix;
    SymmetricRank2kUpdate => Tensor::symmetric_rank2k_update, F32F64, Kernel, Fixed(3) -> Tensor [transpose, alpha, beta, upper] => matrix;
    Baddbmm => Tensor::baddbmm, F32F64, Kernel, Fixed(3) -> Tensor [alpha, beta] => matrix;
    Addbmm => Tensor::addbmm, F32F64, Kernel, Fixed(3) -> Tensor [alpha, beta] => matrix;
    SymmetricMatmulWithSide => Tensor::symmetric_matmul_with_side, F32F64, Kernel, Fixed(2) -> Tensor [upper, side] => matrix;
    TriangularMatmul => Tensor::triangular_matmul, F32F64, Kernel, Fixed(2) -> Tensor [upper, unit_diagonal] => matrix;
    TriangularMatmulWithOptions => Tensor::triangular_matmul_with_options, F32F64, Kernel, Fixed(2) -> Tensor [options] => matrix;
    TriangularMv => Tensor::triangular_mv, F32F64, Kernel, Fixed(2) -> Tensor [upper, unit_diagonal] => matrix;
    TriangularSolveWithOptions => Tensor::triangular_solve_with_options, F32F64, Kernel, Fixed(2) -> Tensor [options] => matrix;
    MatrixCopy => Tensor::matrix_copy, F32F64, Kernel, Fixed(1) -> Tensor [transpose, alpha] => matrix;
    ArgMaxAbs => Tensor::argmax_abs, F32F64, Kernel, Fixed(1) -> Index [] => no_tensor;
    Axpby => ExclusiveTensor::axpby, F32F64, InPlace, Fixed(2) -> Unit [alpha, beta] => no_tensor;
    CopyFrom => ExclusiveTensor::copy_from, F32F64, InPlace, Fixed(2) -> Unit [] => no_tensor;
    Rotate => ExclusiveTensor::rotate, F32F64, InPlace, Fixed(2) -> Unit [c, s] => no_tensor;
    Swap => ExclusiveTensor::swap, F32F64, InPlace, Fixed(2) -> Unit [] => no_tensor;
    BatchMv => Tensor::batch_mv, F32F64, Kernel, Fixed(2) -> Tensor [transpose] => matrix;
    BatchAddmv => Tensor::batch_addmv, F32F64, Kernel, Fixed(3) -> Tensor [alpha, beta, transpose] => matrix;
    BatchTriangularSolve => Tensor::batch_triangular_solve, F32F64, Kernel, Fixed(2) -> Tensor [options] => matrix;
    BatchTriangularSolveVector => Tensor::batch_triangular_solve_vector, F32F64, Kernel, Fixed(2) -> Tensor [options] => matrix;
}

mod batch;
mod extensions;
mod options;

pub use extensions::givens_rotation;
pub use options::{MatrixSide, TriangularOptions};
pub(crate) use options::{RankOptions, RankUpdate};

impl Tensor {
    fn check_linear_peer(&self, rhs: &Self) -> Result<()> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        Ok(())
    }

    /// Computes `beta * self + alpha * lhs @ rhs` for CPU F32/F64 tensors.
    /// The addend must have exactly the output shape; no broadcasting occurs.
    /// A zero beta ignores addend values, and a zero alpha ignores products.
    pub fn addmm(&self, lhs: &Self, rhs: &Self, alpha: f64, beta: f64) -> Result<Self> {
        self.check_linear_peer(lhs)?;
        self.check_linear_peer(rhs)?;
        dispatch!(self, "addmm", addmm, self, lhs, rhs, alpha, beta)
    }

    /// Computes `beta * self + alpha * matrix @ vector` with strict shapes.
    pub fn addmv(&self, matrix: &Self, vector: &Self, alpha: f64, beta: f64) -> Result<Self> {
        if self.rank() != 1 || matrix.rank() != 2 || vector.rank() != 1 {
            return Err(Error::MatmulShapeMismatch {
                lhs: matrix.dims().to_vec(),
                rhs: vector.dims().to_vec(),
            });
        }
        self.check_linear_peer(matrix)?;
        self.check_linear_peer(vector)?;
        dispatch!(self, "addmv", addmv, self, matrix, vector, alpha, beta)
    }

    /// Computes the outer product of two CPU F32/F64 rank-1 tensors.
    pub fn outer(&self, rhs: &Self) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        dispatch!(self, "outer", outer, self, rhs, None, 1.0, 0.0)
    }

    /// Computes `beta * self + alpha * x * y^T` with an exact matrix addend.
    pub fn addr(&self, x: &Self, y: &Self, alpha: f64, beta: f64) -> Result<Self> {
        self.check_linear_peer(x)?;
        self.check_linear_peer(y)?;
        dispatch!(self, "addr", outer, x, y, Some(self), alpha, beta)
    }

    /// Sum of absolute values of all elements of a CPU F32/F64 tensor.
    pub fn norm_l1(&self) -> Result<Self> {
        dispatch!(self, "norm_l1", norm_l1, self)
    }

    /// Computes `A^T A` when `transpose=true`, otherwise `A A^T`.
    /// The result is a full symmetric matrix, not a triangular representation.
    pub fn gram(&self, transpose: bool) -> Result<Self> {
        dispatch!(self, "gram", gram, self, transpose)
    }

    /// Multiplies the symmetric matrix described by one triangle of `self`
    /// with a rank-2 RHS. Values in the other triangle are ignored.
    pub fn symmetric_matmul(&self, rhs: &Self, upper: bool) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        dispatch!(self, "symmetric_matmul", symmetric, self, rhs, upper)
    }

    /// Symmetric matrix-vector multiplication, reading only the chosen triangle.
    pub fn symmetric_mv(&self, rhs: &Self, upper: bool) -> Result<Self> {
        if rhs.rank() != 1 {
            return Err(Error::InvalidRank {
                expected: 1,
                actual: rhs.rank(),
            });
        }
        self.symmetric_matmul(&rhs.unsqueeze(1)?, upper)?.squeeze(1)
    }

    /// Solves `self @ X = rhs` using the specified triangle. The RHS may be
    /// a vector or matrix. Unit diagonal ignores stored diagonal values;
    /// otherwise an exactly zero diagonal is reported before computation.
    pub fn triangular_solve(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        if rhs.rank() == 1 {
            return self
                .triangular_solve(&rhs.unsqueeze(1)?, upper, unit_diagonal)?
                .squeeze(1);
        }
        dispatch!(
            self,
            "triangular_solve",
            triangular,
            self,
            rhs,
            upper,
            unit_diagonal
        )
    }
}

impl ExclusiveTensor {
    /// Restores an ordinary immutable tensor without copying its allocation.
    pub fn into_tensor(self) -> Tensor {
        Tensor(Arc::new(Tensor_ {
            id: TensorId::new(),
            storage: Arc::new(self.storage),
            layout: self.layout,
            dtype: self.dtype,
            device: self.device,
        }))
    }

    /// Updates the exclusive contiguous view: `self <- self + alpha * x`.
    /// CPU F32/F64 only, with exact shape and dtype matching.
    /// A coefficient that converts to zero leaves the destination unchanged.
    pub fn axpy(&mut self, alpha: f64, x: &Tensor) -> Result<()> {
        if self.dtype != x.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype,
                rhs: x.dtype(),
            });
        }
        if !self.device.same_device(x.device()) {
            return Err(Error::DeviceMismatch);
        }
        if self.layout.shape() != x.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.layout.dims().to_vec(),
                rhs: x.dims().to_vec(),
            });
        }
        dispatch_exclusive!(self, "axpy", update_axpy, self, alpha, x)
    }

    /// Scales the exclusive contiguous CPU F32/F64 view in place.
    /// A coefficient that converts to zero clears the view, including NaNs.
    pub fn scale(&mut self, alpha: f64) -> Result<()> {
        dispatch_exclusive!(self, "scale", update_scale, self, alpha)
    }
}
