use crate::tensor::ops::Eager;
use crate::{Error, Result, Tensor};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Matmul;
    /// Computes a rank-2 matrix product on the input device.
    ///
    /// Supports F32/F64 inputs including transposed and strided views, with
    /// layout materialization as needed. The output is always a fresh
    /// row-major contiguous tensor.
    0: Matmul => Tensor::matmul, Kernel, Fixed(2) -> Tensor [] => matmul, Typed(Structured), auto jvp(Bilinear) ir(Plain "rivet.matmul") lowering(StableHlo shared(float));
    /// Computes the Frobenius/L2 norm of all elements.
    9: Norm => Tensor::norm, Kernel, Fixed(1) -> Tensor [] => norm, Typed(Structured), auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.norm") lowering(Decomposition shared(float) => statistics);
    /// Computes the dot product of two same-shaped floating-point vectors.
    10: Dot => Tensor::dot, Kernel, Fixed(2) -> Tensor [] => dot, Typed(Structured), auto jvp(Bilinear) ir(Plain "rivet.dot") lowering(Decomposition shared(float));
    11: Mv => Tensor::mv, Composite, Fixed(2) -> Tensor [] => mv, NoKernel jvp(Composite) ir(Plain "rivet.mv") lowering(StableHlo shared(float));
    /// Performs matrix multiplication after broadcasting leading batch
    /// dimensions. Matrix dimensions remain strict: `[... , m, k]` times
    /// `[... , k, n]` produces `[broadcast(...), m, n]`.
    316: BroadcastMatmul => Tensor::broadcast_matmul, Kernel, Fixed(2) -> Tensor [] => broadcast_matmul, Typed(Structured), auto jvp(Bilinear) ir(Plain "rivet.broadcast_matmul") lowering(StableHlo shared(float));
}

impl Tensor {
    /// Performs strict matrix-vector multiplication: `[m, n] * [n] = [m]`.
    pub fn mv(&self, rhs: &Self) -> Result<Self> {
        bind(primitives::Mv, [self, rhs], ())
    }
}

impl Eager<[&Tensor; 2], ()> for primitives::Mv {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], (): ()) -> Result<Self::Output> {
        if this.rank() != 2 || rhs.rank() != 1 || this.dims()[1] != rhs.dims()[0] {
            return Err(Error::MatmulShapeMismatch {
                lhs: this.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        this.matmul(&rhs.unsqueeze(1)?)?.squeeze(1)
    }
}
