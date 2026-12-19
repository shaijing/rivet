use crate::OpParams;
use crate::Result;
use crate::tensor::ops::Eager;
use crate::tensor::{ExclusiveTensor, Tensor};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Linalg;
    /// Sum of absolute values of all elements of a CPU F32/F64 tensor.
    15: NormL1 => Tensor::norm_l1, Kernel, Fixed(1) -> Tensor [] => norm, Typed(Structured), auto jvp(Custom) jet(Linear) ir(Plain "rivet.norm_l1") lowering(Decomposition, cpu);
    /// Computes the outer product of two CPU F32/F64 rank-1 tensors.
    16: Outer => Tensor::outer, Kernel, Fixed(2) -> Tensor [] => outer, Typed(Structured), auto jvp(Bilinear) ir(Plain "rivet.outer") lowering(StableHlo shared(linalg));
    330: Addmm => Tensor::addmm, Kernel, Fixed(3) -> Tensor [alpha, beta] => addmm, Structured jvp(Custom) jet(Recurrence) ir(Coefficients "rivet.addmm") lowering(Decomposition, cpu);
    331: Addmv => Tensor::addmv, Kernel, Fixed(3) -> Tensor [alpha, beta] => addmv, Structured jvp(Custom) jet(Recurrence) ir(Coefficients "rivet.addmv") lowering(Decomposition, cpu);
    332: Addr => Tensor::addr, Kernel, Fixed(3) -> Tensor [alpha, beta] => addr, Structured jvp(Custom) jet(Recurrence) ir(Coefficients "rivet.addr") lowering(Decomposition, cpu);
    333: Gram => Tensor::gram, Kernel, Fixed(1) -> Tensor [transpose] => gram, Structured jvp(Custom) jet(Recurrence) ir(Transpose "rivet.gram") lowering(StableHlo shared(linalg));
    334: SymmetricMatmul => Tensor::symmetric_matmul, Kernel, Fixed(2) -> Tensor [upper] => symmetric_matmul, Structured jvp(Bilinear) ir(Upper "rivet.symmetric_matmul") lowering(Decomposition shared(linalg) => structured);
    335: SymmetricMv => Tensor::symmetric_mv, Kernel, Fixed(2) -> Tensor [upper] => symmetric_mv, Structured jvp(Bilinear) ir(Upper "rivet.symmetric_mv") lowering(Decomposition shared(linalg) => structured);
    336: TriangularSolve => Tensor::triangular_solve, Kernel, Fixed(2) -> Tensor [upper, unit_diagonal] => triangular_solve, Structured jvp(Custom) jet(Recurrence) ir(Triangle "rivet.triangular_solve") lowering(StableHlo shared(linalg) => triangular);
    337: Axpy => ExclusiveTensor::axpy, InPlace, Fixed(2) -> Unit [alpha] => no_tensor, exclusive jvp(NonDifferentiable);
    338: Scale => ExclusiveTensor::scale, InPlace, Fixed(1) -> Unit [alpha] => no_tensor, exclusive jvp(NonDifferentiable);
    339: SymmetricRank1Update => Tensor::symmetric_rank1_update, Kernel, Fixed(2) -> Tensor [alpha, beta, upper] => symmetric_rank1_update, Structured jvp(Custom) jet(Recurrence) ir(RankUpdate "rivet.symmetric_rank1_update") lowering(Decomposition shared(linalg) => structured);
    340: SymmetricRank2Update => Tensor::symmetric_rank2_update, Kernel, Fixed(3) -> Tensor [alpha, beta, upper] => symmetric_rank2_update, Structured jvp(Custom) jet(Recurrence) ir(RankUpdate "rivet.symmetric_rank2_update") lowering(Decomposition shared(linalg) => structured);
    341: GramUpdate => Tensor::gram_update, Kernel, Fixed(2) -> Tensor [transpose, alpha, beta, upper] => gram_update, Structured jvp(Custom) jet(Recurrence) ir(GramUpdate "rivet.gram_update") lowering(Decomposition shared(linalg) => structured);
    342: SymmetricRank2kUpdate => Tensor::symmetric_rank2k_update, Kernel, Fixed(3) -> Tensor [transpose, alpha, beta, upper] => symmetric_rank2k_update, Structured jvp(Custom) jet(Recurrence) ir(GramUpdate "rivet.symmetric_rank2k_update") lowering(Decomposition shared(linalg) => structured);
    343: Baddbmm => Tensor::baddbmm, Kernel, Fixed(3) -> Tensor [alpha, beta] => baddbmm, Structured jvp(Custom) jet(Recurrence) ir(Coefficients "rivet.baddbmm") lowering(Decomposition, cpu);
    344: Addbmm => Tensor::addbmm, Kernel, Fixed(3) -> Tensor [alpha, beta] => addbmm, Structured jvp(Custom) jet(Recurrence) ir(Coefficients "rivet.addbmm") lowering(Decomposition, cpu);
    345: SymmetricMatmulWithSide => Tensor::symmetric_matmul_with_side, Kernel, Fixed(2) -> Tensor [upper, side] => symmetric_matmul_with_side, Structured jvp(Bilinear) ir(Symmetric "rivet.symmetric_matmul_with_side") lowering(Decomposition shared(linalg) => structured);
    346: TriangularMatmul => Tensor::triangular_matmul, Kernel, Fixed(2) -> Tensor [upper, unit_diagonal] => triangular_matmul, Structured jvp(Custom) jet(Recurrence) ir(Triangle "rivet.triangular_matmul") lowering(Decomposition shared(linalg) => structured);
    347: TriangularMatmulWithOptions => Tensor::triangular_matmul_with_options, Kernel, Fixed(2) -> Tensor [options] => triangular_matmul_with_options, Structured jvp(Custom) jet(Recurrence) ir(Triangular "rivet.triangular_matmul_with_options") lowering(Decomposition shared(linalg) => structured);
    348: TriangularMv => Tensor::triangular_mv, Kernel, Fixed(2) -> Tensor [upper, unit_diagonal] => triangular_mv, Structured jvp(Custom) jet(Recurrence) ir(Triangle "rivet.triangular_mv") lowering(Decomposition shared(linalg) => structured);
    349: TriangularSolveWithOptions => Tensor::triangular_solve_with_options, Kernel, Fixed(2) -> Tensor [options] => triangular_solve_with_options, Structured jvp(Custom) jet(Recurrence) ir(Triangular "rivet.triangular_solve_with_options") lowering(StableHlo shared(linalg) => triangular);
    350: MatrixCopy => Tensor::matrix_copy, Kernel, Fixed(1) -> Tensor [transpose, alpha] => matrix_copy, Structured jvp(Linear) ir(MatrixCopy "rivet.matrix_copy") lowering(Decomposition, cpu);
    351: ArgMaxAbs => Tensor::argmax_abs, Kernel, Fixed(1) -> Index [] => no_tensor, Structured jvp(Zero);
    352: Axpby => ExclusiveTensor::axpby, InPlace, Fixed(2) -> Unit [alpha, beta] => no_tensor, exclusive jvp(NonDifferentiable);
    353: CopyFrom => ExclusiveTensor::copy_from, InPlace, Fixed(2) -> Unit [] => no_tensor, exclusive jvp(NonDifferentiable);
    354: Rotate => ExclusiveTensor::rotate, InPlace, Fixed(2) -> Unit [c, s] => no_tensor, exclusive(write) jvp(NonDifferentiable);
    355: Swap => ExclusiveTensor::swap, InPlace, Fixed(2) -> Unit [] => no_tensor, exclusive(write) jvp(NonDifferentiable);
    356: BatchMv => Tensor::batch_mv, Kernel, Fixed(2) -> Tensor [transpose] => batch_mv, Structured jvp(Bilinear) ir(Transpose "rivet.batch_mv") lowering(Decomposition shared(linalg));
    357: BatchAddmv => Tensor::batch_addmv, Kernel, Fixed(3) -> Tensor [alpha, beta, transpose] => batch_addmv, Structured jvp(Custom) jet(Recurrence) ir(BatchAddmv "rivet.batch_addmv") lowering(Decomposition, cpu);
    358: BatchTriangularSolve => Tensor::batch_triangular_solve, Kernel, Fixed(2) -> Tensor [options] => batch_triangular_solve, Structured jvp(Custom) jet(Recurrence) ir(Triangular "rivet.batch_triangular_solve") lowering(StableHlo shared(linalg) => triangular);
    359: BatchTriangularSolveVector => Tensor::batch_triangular_solve_vector, Kernel, Fixed(2) -> Tensor [options] => batch_triangular_solve_vector, Structured jvp(Custom) jet(Recurrence) ir(Triangular "rivet.batch_triangular_solve_vector") lowering(StableHlo shared(linalg) => triangular);
    296: BaddbmmInPlace => ExclusiveTensor::baddbmm as "baddbmm_", InPlace, Fixed(3) -> Unit [alpha, beta] => matrix_update(Baddbmm), exclusive jvp(NonDifferentiable);
    314: AddbmmInPlace => ExclusiveTensor::addbmm as "addbmm_", InPlace, Fixed(3) -> Unit [alpha, beta] => matrix_update(Addbmm), exclusive jvp(NonDifferentiable);
    363: GramInPlace => ExclusiveTensor::gram as "gram_", InPlace, Fixed(2) -> Unit [transpose] => matrix_overwrite(Gram), exclusive jvp(NonDifferentiable);
    364: GramUpdateInPlace => ExclusiveTensor::gram_update as "gram_update_", InPlace, Fixed(2) -> Unit [transpose, alpha, beta, upper] => matrix_update(GramUpdate), exclusive jvp(NonDifferentiable);
    365: SymmetricRank1UpdateInPlace => ExclusiveTensor::symmetric_rank1_update as "symmetric_rank1_update_", InPlace, Fixed(2) -> Unit [alpha, beta, upper] => matrix_update(SymmetricRank1Update), exclusive jvp(NonDifferentiable);
    366: SymmetricRank2UpdateInPlace => ExclusiveTensor::symmetric_rank2_update as "symmetric_rank2_update_", InPlace, Fixed(3) -> Unit [alpha, beta, upper] => matrix_update(SymmetricRank2Update), exclusive jvp(NonDifferentiable);
    367: SymmetricRank2kUpdateInPlace => ExclusiveTensor::symmetric_rank2k_update as "symmetric_rank2k_update_", InPlace, Fixed(3) -> Unit [transpose, alpha, beta, upper] => matrix_update(SymmetricRank2kUpdate), exclusive jvp(NonDifferentiable);
    368: AddmmInPlace => ExclusiveTensor::addmm as "addmm_", InPlace, Fixed(3) -> Unit [alpha, beta] => matrix_update(Addmm), exclusive jvp(NonDifferentiable);
    369: AddmvInPlace => ExclusiveTensor::addmv as "addmv_", InPlace, Fixed(3) -> Unit [alpha, beta] => matrix_update(Addmv), exclusive jvp(NonDifferentiable);
    370: AddrInPlace => ExclusiveTensor::addr as "addr_", InPlace, Fixed(3) -> Unit [alpha, beta] => matrix_update(Addr), exclusive jvp(NonDifferentiable);
    371: BatchAddmvInPlace => ExclusiveTensor::batch_addmv as "batch_addmv_", InPlace, Fixed(3) -> Unit [alpha, beta, transpose] => matrix_update(BatchAddmv), exclusive jvp(NonDifferentiable);
    372: BatchTriangularSolveInPlace => ExclusiveTensor::batch_triangular_solve as "batch_triangular_solve_", InPlace, Fixed(2) -> Unit [options] => solve_into(BatchTriangularSolve), exclusive jvp(NonDifferentiable);
    373: BatchTriangularSolveVectorInPlace => ExclusiveTensor::batch_triangular_solve_vector as "batch_triangular_solve_vector_", InPlace, Fixed(2) -> Unit [options] => solve_into(BatchTriangularSolveVector), exclusive jvp(NonDifferentiable);
    /// Solve A X = B for a square matrix and a vector or matrix right-hand side.
    374: Solve => Tensor::solve, Kernel, Fixed(2) -> Tensor [] => solve, Structured, auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.solve") lowering(Decomposition shared(linalg) => structured);
    /// Invert a square F32 or F64 matrix.
    375: Inv => Tensor::inv, Kernel, Fixed(1) -> Tensor [] => lapack_square, Structured, auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.inv") lowering(Decomposition shared(linalg) => structured);
    /// Return the determinant as a scalar tensor.
    376: Det => Tensor::det, Kernel, Fixed(1) -> Tensor [] => determinant, Structured, auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.det") lowering(Decomposition shared(linalg) => structured);
    /// Lower Cholesky factor of a positive definite matrix, using the lower triangle.
    377: Cholesky => Tensor::cholesky, Kernel, Fixed(1) -> Tensor [] => lapack_square, Structured, auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.cholesky") lowering(StableHlo shared(linalg));
    /// Reduced QR factorization (Q, R).
    378: Qr => Tensor::qr, Kernel, Fixed(1) -> Pair [] => qr, Structured, auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.qr") lowering(VendorFfi shared(linalg) => factor(geqrf));
    /// Reduced singular value decomposition (U, S, Vt), in descending order.
    379: Svd => Tensor::svd, Kernel, Fixed(1) -> Triple [] => svd, Structured, auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.svd") lowering(VendorFfi shared(linalg) => factor(gesvd));
    /// Ascending eigenvalues and column eigenvectors of a symmetric matrix, using its lower triangle.
    380: Eigh => Tensor::eigh, Kernel, Fixed(1) -> Pair [] => eigh, Structured, auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.eigh") lowering(VendorFfi shared(linalg) => factor(syev));
    /// Partial pivoting LU with A = P @ L @ U.
    381: Lu => Tensor::lu, Kernel, Fixed(1) -> Triple [] => lu, Structured, auto jvp(Custom) jet(Recurrence) ir(Plain "rivet.lu") lowering(VendorFfi shared(linalg) => factor(getrf));
}

mod batch;
mod extensions;
mod options;

pub use extensions::givens_rotation;
pub use options::{MatrixSide, TriangularOptions};
pub(crate) use options::{RankOptions, RankUpdate};

impl Tensor {
    /// Computes `beta * self + alpha * lhs @ rhs` for CPU F32/F64 tensors.
    /// The addend must have exactly the output shape; no broadcasting occurs.
    /// A zero beta ignores addend values, and a zero alpha ignores products.
    pub fn addmm(&self, lhs: &Self, rhs: &Self, alpha: f64, beta: f64) -> Result<Self> {
        bind(primitives::Addmm, [self, lhs, rhs], (alpha, beta))
    }

    /// Computes `beta * self + alpha * matrix @ vector` with strict shapes.
    pub fn addmv(&self, matrix: &Self, vector: &Self, alpha: f64, beta: f64) -> Result<Self> {
        bind(primitives::Addmv, [self, matrix, vector], (alpha, beta))
    }

    /// Computes `beta * self + alpha * x * y^T` with an exact matrix addend.
    pub fn addr(&self, x: &Self, y: &Self, alpha: f64, beta: f64) -> Result<Self> {
        bind(primitives::Addr, [self, x, y], (alpha, beta))
    }

    /// Computes `A^T A` when `transpose=true`, otherwise `A A^T`.
    /// The result is a full symmetric matrix, not a triangular representation.
    pub fn gram(&self, transpose: bool) -> Result<Self> {
        bind(primitives::Gram, [self], transpose)
    }

    /// Multiplies the symmetric matrix described by one triangle of `self`
    /// with a rank-2 RHS. Values in the other triangle are ignored.
    pub fn symmetric_matmul(&self, rhs: &Self, upper: bool) -> Result<Self> {
        bind(primitives::SymmetricMatmul, [self, rhs], upper)
    }

    /// Symmetric matrix-vector multiplication, reading only the chosen triangle.
    pub fn symmetric_mv(&self, rhs: &Self, upper: bool) -> Result<Self> {
        bind(primitives::SymmetricMv, [self, rhs], upper)
    }

    /// Solves `self @ X = rhs` using the specified triangle. The RHS may be
    /// a vector or matrix. Unit diagonal ignores stored diagonal values;
    /// otherwise an exactly zero diagonal is reported before computation.
    pub fn triangular_solve(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        bind(
            primitives::TriangularSolve,
            [self, rhs],
            (upper, unit_diagonal),
        )
    }
}

impl ExclusiveTensor {
    /// Updates the exclusive contiguous view: `self <- self + alpha * x`.
    /// CPU F32/F64 only, with exact shape and dtype matching.
    /// A coefficient that converts to zero leaves the destination unchanged.
    pub fn axpy(&mut self, alpha: f64, x: &Tensor) -> Result<()> {
        bind(primitives::Axpy, (self, x), alpha)
    }

    /// Scales the exclusive contiguous CPU F32/F64 view in place.
    /// A coefficient that converts to zero clears the view, including NaNs.
    pub fn scale(&mut self, alpha: f64) -> Result<()> {
        bind(primitives::Scale, self, alpha)
    }
}

impl Eager<[&Tensor; 3], (f64, f64)> for primitives::Addmm {
    type Output = Tensor;

    fn eager(
        self,
        [this, lhs, rhs]: [&Tensor; 3],
        (alpha, beta): (f64, f64),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Addmm>(
            &[this, lhs, rhs],
            &OpParams::Coefficients { alpha, beta },
        )
    }
}

impl Eager<[&Tensor; 3], (f64, f64)> for primitives::Addmv {
    type Output = Tensor;

    fn eager(
        self,
        [this, matrix, vector]: [&Tensor; 3],
        (alpha, beta): (f64, f64),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Addmv>(
            &[this, matrix, vector],
            &OpParams::Coefficients { alpha, beta },
        )
    }
}

impl Eager<[&Tensor; 3], (f64, f64)> for primitives::Addr {
    type Output = Tensor;

    fn eager(self, [this, x, y]: [&Tensor; 3], (alpha, beta): (f64, f64)) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Addr>(
            &[this, x, y],
            &OpParams::Coefficients { alpha, beta },
        )
    }
}

impl Eager<[&Tensor; 1], bool> for primitives::Gram {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], transpose: bool) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Gram>(
            &[this],
            &OpParams::Transpose(transpose),
        )
    }
}

impl Eager<[&Tensor; 2], bool> for primitives::SymmetricMatmul {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], upper: bool) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::SymmetricMatmul>(
            &[this, rhs],
            &OpParams::Upper { upper },
        )
    }
}

impl Eager<[&Tensor; 2], bool> for primitives::SymmetricMv {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], upper: bool) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::SymmetricMv>(
            &[this, rhs],
            &OpParams::Upper { upper },
        )
    }
}

impl Eager<[&Tensor; 2], (bool, bool)> for primitives::TriangularSolve {
    type Output = Tensor;

    fn eager(
        self,
        [this, rhs]: [&Tensor; 2],
        (upper, unit_diagonal): (bool, bool),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::TriangularSolve>(
            &[this, rhs],
            &OpParams::Triangle {
                upper,
                unit_diagonal,
            },
        )
    }
}

impl Eager<(&mut ExclusiveTensor, &Tensor), f64> for primitives::Axpy {
    type Output = ();

    fn eager(self, (this, x): (&mut ExclusiveTensor, &Tensor), alpha: f64) -> Result<Self::Output> {
        this.update::<markers::Axpy>([x], &OpParams::Alpha(alpha))
    }
}

impl Eager<&mut ExclusiveTensor, f64> for primitives::Scale {
    type Output = ();

    fn eager(self, this: &mut ExclusiveTensor, alpha: f64) -> Result<Self::Output> {
        this.update::<markers::Scale>([], &OpParams::Alpha(alpha))
    }
}
