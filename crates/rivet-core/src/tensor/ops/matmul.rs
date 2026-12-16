use crate::{Error, Result, Tensor};
use crate::{OpId, OpParams};

crate::tensor::ops::define_ops! { Matmul;
    Matmul => Tensor::matmul, Kernel, Fixed(2) -> Tensor [] => matrix, Structured;
    Norm => Tensor::norm, Kernel, Fixed(1) -> Tensor [] => reduce, Structured;
    Dot => Tensor::dot, Kernel, Fixed(2) -> Tensor [] => matrix, Structured;
    Mv => Tensor::mv, Composite, Fixed(2) -> Tensor [] => matrix, binary;
    BroadcastMatmul => Tensor::broadcast_matmul, Kernel, Fixed(2) -> Tensor [] => matrix, Structured;
}

impl Tensor {
    /// Computes the dot product of two same-shaped floating-point vectors.
    pub fn dot(&self, rhs: &Self) -> Result<Self> {
        Self::apply_one(OpId::Dot, &[self, rhs], &OpParams::None)
    }

    /// Computes the Frobenius/L2 norm of all elements.
    pub fn norm(&self) -> Result<Self> {
        Self::apply_one(OpId::Norm, &[self], &OpParams::None)
    }

    /// Computes a rank-2 matrix product using the CPU GEMM backend.
    ///
    /// Supports F32/F64 inputs including transposed and strided views, with
    /// native kernels for supported layouts. The output is always a fresh
    /// row-major contiguous tensor.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        Self::apply_one(OpId::Matmul, &[self, rhs], &OpParams::None)
    }

    /// Performs strict matrix-vector multiplication: `[m, n] * [n] = [m]`.
    pub fn mv(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 2 || rhs.rank() != 1 || self.dims()[1] != rhs.dims()[0] {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        self.matmul(&rhs.unsqueeze(1)?)?.squeeze(1)
    }

    /// Performs matrix multiplication after broadcasting leading batch
    /// dimensions. Matrix dimensions remain strict: `[... , m, k]` times
    /// `[... , k, n]` produces `[broadcast(...), m, n]`.
    pub fn broadcast_matmul(&self, rhs: &Self) -> Result<Self> {
        Self::apply_one(OpId::BroadcastMatmul, &[self, rhs], &OpParams::None)
    }
}
