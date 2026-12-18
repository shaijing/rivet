//! Public CPU F32/F64 extensions over the typed linear algebra kernels.
use super::*;

impl Tensor {
    /// Computes beta*C + alpha*x*x^T. Reads only C's selected triangle
    /// and returns a complete symmetric matrix.
    pub fn symmetric_rank1_update(
        &self,
        x: &Self,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        bind(
            primitives::SymmetricRank1Update,
            [self, x],
            (alpha, beta, upper),
        )
    }

    /// Computes beta*C + alpha*(x*y^T + y*x^T), returning full symmetry.
    pub fn symmetric_rank2_update(
        &self,
        x: &Self,
        y: &Self,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        bind(
            primitives::SymmetricRank2Update,
            [self, x, y],
            (alpha, beta, upper),
        )
    }

    /// Computes beta*C + alpha*A*A^T, or alpha*A^T*A when transpose=true.
    pub fn gram_update(
        &self,
        a: &Self,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        bind(
            primitives::GramUpdate,
            [self, a],
            (transpose, alpha, beta, upper),
        )
    }

    /// Computes beta*C + alpha*(A*B^T+B*A^T); transpose=true instead
    /// uses A^T*B+B^T*A. A and B must have the same shape.
    pub fn symmetric_rank2k_update(
        &self,
        a: &Self,
        b: &Self,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<Self> {
        bind(
            primitives::SymmetricRank2kUpdate,
            [self, a, b],
            (transpose, alpha, beta, upper),
        )
    }

    /// Adds a matrix product per broadcast batch. The addend must exactly
    /// match the resulting batch shape; no addend broadcasting occurs.
    pub fn baddbmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        bind(primitives::Baddbmm, [self, a, b], (alpha, beta))
    }

    /// Adds the sum of all products across the broadcast batch dimensions.
    /// Writes every product directly into one matrix allocation.
    pub fn addbmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        bind(primitives::Addbmm, [self, a, b], (alpha, beta))
    }

    /// Computes A*B or B*A using the chosen triangle of symmetric A=self.
    pub fn symmetric_matmul_with_side(
        &self,
        rhs: &Self,
        upper: bool,
        side: MatrixSide,
    ) -> Result<Self> {
        bind(
            primitives::SymmetricMatmulWithSide,
            [self, rhs],
            (upper, side),
        )
    }

    /// Left-side triangular multiplication; unused triangle is ignored.
    pub fn triangular_matmul(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        bind(
            primitives::TriangularMatmul,
            [self, rhs],
            (upper, unit_diagonal),
        )
    }

    pub fn triangular_matmul_with_options(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        bind(
            primitives::TriangularMatmulWithOptions,
            [self, rhs],
            options,
        )
    }

    /// Left-side triangular matrix-vector product, using TRMV when possible.
    pub fn triangular_mv(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        bind(
            primitives::TriangularMv,
            [self, rhs],
            (upper, unit_diagonal),
        )
    }

    /// Solves op(A)*X=B or X*op(A)=B. Triangle refers to A before
    /// transposition. A vector RHS is supported for left-side solves.
    pub fn triangular_solve_with_options(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        bind(primitives::TriangularSolveWithOptions, [self, rhs], options)
    }

    /// Makes an independent contiguous copy, optionally transposing and
    /// scaling. A zero coefficient clears the output without reading values.
    pub fn matrix_copy(&self, transpose: bool, alpha: f64) -> Result<Self> {
        bind(primitives::MatrixCopy, [self], (transpose, alpha))
    }

    /// Returns a flattened logical index. Ties choose the first index;
    /// any NaN chooses the first NaN, consistently across BLAS providers.
    /// Empty tensors are rejected. CPU F32/F64 only.
    pub fn argmax_abs(&self) -> Result<usize> {
        bind(primitives::ArgMaxAbs, [self], ())
    }
}

impl ExclusiveTensor {
    /// Computes beta*self + alpha*A*B per broadcast batch in the existing
    /// contiguous CPU F32/F64 view. Its shape must exactly match the result.
    /// Zero coefficients ignore operand values, including NaNs.
    pub fn baddbmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        bind(primitives::BaddbmmInPlace, (self, a, b), (alpha, beta))
    }

    /// Adds the ordered sum of broadcast batch products into this contiguous
    /// matrix. beta scales the destination once, before any products are added.
    pub fn addbmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        bind(primitives::AddbmmInPlace, (self, a, b), (alpha, beta))
    }

    /// Overwrites this contiguous matrix with A*A^T, or A^T*A when transpose
    /// is true. Existing destination values are ignored, including NaNs.
    pub fn gram(&mut self, a: &Tensor, transpose: bool) -> Result<()> {
        bind(primitives::GramInPlace, (self, a), transpose)
    }

    /// Computes beta*self + alpha*A*A^T (A^T*A when transpose=true), reading
    /// only the selected seed triangle and publishing a full symmetric matrix.
    pub fn gram_update(
        &mut self,
        a: &Tensor,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<()> {
        bind(
            primitives::GramUpdateInPlace,
            (self, a),
            (transpose, alpha, beta, upper),
        )
    }

    /// Computes beta*self + alpha*x*x^T in this contiguous matrix, using only
    /// the selected seed triangle and mirroring the result to the other half.
    pub fn symmetric_rank1_update(
        &mut self,
        x: &Tensor,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<()> {
        bind(
            primitives::SymmetricRank1UpdateInPlace,
            (self, x),
            (alpha, beta, upper),
        )
    }

    /// Computes beta*self + alpha*(x*y^T+y*x^T) in this contiguous matrix.
    /// Only the selected seed triangle is read; the result is fully symmetric.
    pub fn symmetric_rank2_update(
        &mut self,
        x: &Tensor,
        y: &Tensor,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<()> {
        bind(
            primitives::SymmetricRank2UpdateInPlace,
            (self, x, y),
            (alpha, beta, upper),
        )
    }

    /// Computes beta*self + alpha*(A*B^T+B*A^T), or A^T*B+B^T*A when
    /// transpose=true, preserving the selected-triangle seed semantics.
    pub fn symmetric_rank2k_update(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        transpose: bool,
        alpha: f64,
        beta: f64,
        upper: bool,
    ) -> Result<()> {
        bind(
            primitives::SymmetricRank2kUpdateInPlace,
            (self, a, b),
            (transpose, alpha, beta, upper),
        )
    }

    /// Updates an exclusive contiguous matrix without allocating an output.
    pub fn addmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        bind(primitives::AddmmInPlace, (self, a, b), (alpha, beta))
    }
    /// Updates an exclusive contiguous vector without allocating an output.
    pub fn addmv(&mut self, a: &Tensor, x: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        bind(primitives::AddmvInPlace, (self, a, x), (alpha, beta))
    }
    /// Computes beta*self + alpha*x*y^T in the existing allocation.
    pub fn addr(&mut self, x: &Tensor, y: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        bind(primitives::AddrInPlace, (self, x, y), (alpha, beta))
    }
    /// Fused self <- alpha*x + beta*self. Zero coefficients ignore their
    /// operand values, including NaNs. Exact peer shapes are required.
    pub fn axpby(&mut self, alpha: f64, x: &Tensor, beta: f64) -> Result<()> {
        bind(primitives::Axpby, (self, x), (alpha, beta))
    }

    /// Copies a matching tensor's logical values into the existing view.
    pub fn copy_from(&mut self, x: &Tensor) -> Result<()> {
        bind(primitives::CopyFrom, (self, x), ())
    }

    /// Applies x'=c*x+s*y and y'=c*y-s*x to two separate exclusive views.
    pub fn rotate(&mut self, y: &mut Self, c: f64, s: f64) -> Result<()> {
        bind(primitives::Rotate, (self, y), (c, s))
    }

    pub fn swap(&mut self, y: &mut Self) -> Result<()> {
        bind(primitives::Swap, (self, y), ())
    }
}

/// Constructs a Givens rotation: returns (c,s,r) with c*a+s*b=r and
/// c*b-s*a=0. Rejects nonfinite inputs; intermediate scaling avoids overflow.
pub fn givens_rotation(a: f64, b: f64) -> Option<(f64, f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    Some(crate::tensor::ops::internal_kernel::givens(a, b))
}

impl PrimitiveOp<[&Tensor; 2], (f64, f64, bool)> for primitives::SymmetricRank1Update {
    type Output = Tensor;

    fn eager(
        self,
        [this, x]: [&Tensor; 2],
        (alpha, beta, upper): (f64, f64, bool),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::SymmetricRank1Update>(
            &[this, x],
            &OpParams::RankUpdate { alpha, beta, upper },
        )
    }
}

impl PrimitiveOp<[&Tensor; 3], (f64, f64, bool)> for primitives::SymmetricRank2Update {
    type Output = Tensor;

    fn eager(
        self,
        [this, x, y]: [&Tensor; 3],
        (alpha, beta, upper): (f64, f64, bool),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::SymmetricRank2Update>(
            &[this, x, y],
            &OpParams::RankUpdate { alpha, beta, upper },
        )
    }
}

impl PrimitiveOp<[&Tensor; 2], (bool, f64, f64, bool)> for primitives::GramUpdate {
    type Output = Tensor;

    fn eager(
        self,
        [this, a]: [&Tensor; 2],
        (transpose, alpha, beta, upper): (bool, f64, f64, bool),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::GramUpdate>(
            &[this, a],
            &OpParams::GramUpdate {
                transpose,
                alpha,
                beta,
                upper,
            },
        )
    }
}

impl PrimitiveOp<[&Tensor; 3], (bool, f64, f64, bool)> for primitives::SymmetricRank2kUpdate {
    type Output = Tensor;

    fn eager(
        self,
        [this, a, b]: [&Tensor; 3],
        (transpose, alpha, beta, upper): (bool, f64, f64, bool),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::SymmetricRank2kUpdate>(
            &[this, a, b],
            &OpParams::GramUpdate {
                transpose,
                alpha,
                beta,
                upper,
            },
        )
    }
}

impl PrimitiveOp<[&Tensor; 3], (f64, f64)> for primitives::Baddbmm {
    type Output = Tensor;

    fn eager(self, [this, a, b]: [&Tensor; 3], (alpha, beta): (f64, f64)) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Baddbmm>(
            &[this, a, b],
            &OpParams::Coefficients { alpha, beta },
        )
    }
}

impl PrimitiveOp<[&Tensor; 3], (f64, f64)> for primitives::Addbmm {
    type Output = Tensor;

    fn eager(self, [this, a, b]: [&Tensor; 3], (alpha, beta): (f64, f64)) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Addbmm>(
            &[this, a, b],
            &OpParams::Coefficients { alpha, beta },
        )
    }
}

impl PrimitiveOp<[&Tensor; 2], (bool, MatrixSide)> for primitives::SymmetricMatmulWithSide {
    type Output = Tensor;

    fn eager(
        self,
        [this, rhs]: [&Tensor; 2],
        (upper, side): (bool, MatrixSide),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::SymmetricMatmulWithSide>(
            &[this, rhs],
            &OpParams::Symmetric { upper, side },
        )
    }
}

impl PrimitiveOp<[&Tensor; 2], (bool, bool)> for primitives::TriangularMatmul {
    type Output = Tensor;

    fn eager(
        self,
        [this, rhs]: [&Tensor; 2],
        (upper, unit_diagonal): (bool, bool),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::TriangularMatmul>(
            &[this, rhs],
            &OpParams::Triangle {
                upper,
                unit_diagonal,
            },
        )
    }
}

impl PrimitiveOp<[&Tensor; 2], TriangularOptions> for primitives::TriangularMatmulWithOptions {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], options: TriangularOptions) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::TriangularMatmulWithOptions>(
            &[this, rhs],
            &OpParams::Triangular { options },
        )
    }
}

impl PrimitiveOp<[&Tensor; 2], (bool, bool)> for primitives::TriangularMv {
    type Output = Tensor;

    fn eager(
        self,
        [this, rhs]: [&Tensor; 2],
        (upper, unit_diagonal): (bool, bool),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::TriangularMv>(
            &[this, rhs],
            &OpParams::Triangle {
                upper,
                unit_diagonal,
            },
        )
    }
}

impl PrimitiveOp<[&Tensor; 2], TriangularOptions> for primitives::TriangularSolveWithOptions {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], options: TriangularOptions) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::TriangularSolveWithOptions>(
            &[this, rhs],
            &OpParams::Triangular { options },
        )
    }
}

impl PrimitiveOp<[&Tensor; 1], (bool, f64)> for primitives::MatrixCopy {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], (transpose, alpha): (bool, f64)) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::MatrixCopy>(
            &[this],
            &OpParams::MatrixCopy { transpose, alpha },
        )
    }
}

impl PrimitiveOp<[&Tensor; 1], ()> for primitives::ArgMaxAbs {
    type Output = usize;

    fn eager(self, [this]: [&Tensor; 1], (): ()) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::ArgMaxAbs>(&[this], &OpParams::None)
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor, &Tensor), (f64, f64)>
    for primitives::BaddbmmInPlace
{
    type Output = ();

    fn eager(
        self,
        (this, a, b): (&mut ExclusiveTensor, &Tensor, &Tensor),
        (alpha, beta): (f64, f64),
    ) -> Result<Self::Output> {
        this.update::<markers::BaddbmmInPlace>([a, b], &OpParams::Coefficients { alpha, beta })
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor, &Tensor), (f64, f64)>
    for primitives::AddbmmInPlace
{
    type Output = ();

    fn eager(
        self,
        (this, a, b): (&mut ExclusiveTensor, &Tensor, &Tensor),
        (alpha, beta): (f64, f64),
    ) -> Result<Self::Output> {
        this.update::<markers::AddbmmInPlace>([a, b], &OpParams::Coefficients { alpha, beta })
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor), bool> for primitives::GramInPlace {
    type Output = ();

    fn eager(
        self,
        (this, a): (&mut ExclusiveTensor, &Tensor),
        transpose: bool,
    ) -> Result<Self::Output> {
        this.update::<markers::GramInPlace>([a], &OpParams::Transpose(transpose))
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor), (bool, f64, f64, bool)>
    for primitives::GramUpdateInPlace
{
    type Output = ();

    fn eager(
        self,
        (this, a): (&mut ExclusiveTensor, &Tensor),
        (transpose, alpha, beta, upper): (bool, f64, f64, bool),
    ) -> Result<Self::Output> {
        this.update::<markers::GramUpdateInPlace>(
            [a],
            &OpParams::GramUpdate {
                transpose,
                alpha,
                beta,
                upper,
            },
        )
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor), (f64, f64, bool)>
    for primitives::SymmetricRank1UpdateInPlace
{
    type Output = ();

    fn eager(
        self,
        (this, x): (&mut ExclusiveTensor, &Tensor),
        (alpha, beta, upper): (f64, f64, bool),
    ) -> Result<Self::Output> {
        this.update::<markers::SymmetricRank1UpdateInPlace>(
            [x],
            &OpParams::RankUpdate { alpha, beta, upper },
        )
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor, &Tensor), (f64, f64, bool)>
    for primitives::SymmetricRank2UpdateInPlace
{
    type Output = ();

    fn eager(
        self,
        (this, x, y): (&mut ExclusiveTensor, &Tensor, &Tensor),
        (alpha, beta, upper): (f64, f64, bool),
    ) -> Result<Self::Output> {
        this.update::<markers::SymmetricRank2UpdateInPlace>(
            [x, y],
            &OpParams::RankUpdate { alpha, beta, upper },
        )
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor, &Tensor), (bool, f64, f64, bool)>
    for primitives::SymmetricRank2kUpdateInPlace
{
    type Output = ();

    fn eager(
        self,
        (this, a, b): (&mut ExclusiveTensor, &Tensor, &Tensor),
        (transpose, alpha, beta, upper): (bool, f64, f64, bool),
    ) -> Result<Self::Output> {
        this.update::<markers::SymmetricRank2kUpdateInPlace>(
            [a, b],
            &OpParams::GramUpdate {
                transpose,
                alpha,
                beta,
                upper,
            },
        )
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor, &Tensor), (f64, f64)>
    for primitives::AddmmInPlace
{
    type Output = ();

    fn eager(
        self,
        (this, a, b): (&mut ExclusiveTensor, &Tensor, &Tensor),
        (alpha, beta): (f64, f64),
    ) -> Result<Self::Output> {
        this.update::<markers::AddmmInPlace>([a, b], &OpParams::Coefficients { alpha, beta })
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor, &Tensor), (f64, f64)>
    for primitives::AddmvInPlace
{
    type Output = ();

    fn eager(
        self,
        (this, a, x): (&mut ExclusiveTensor, &Tensor, &Tensor),
        (alpha, beta): (f64, f64),
    ) -> Result<Self::Output> {
        this.update::<markers::AddmvInPlace>([a, x], &OpParams::Coefficients { alpha, beta })
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor, &Tensor), (f64, f64)> for primitives::AddrInPlace {
    type Output = ();

    fn eager(
        self,
        (this, x, y): (&mut ExclusiveTensor, &Tensor, &Tensor),
        (alpha, beta): (f64, f64),
    ) -> Result<Self::Output> {
        this.update::<markers::AddrInPlace>([x, y], &OpParams::Coefficients { alpha, beta })
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor), (f64, f64)> for primitives::Axpby {
    type Output = ();

    fn eager(
        self,
        (this, x): (&mut ExclusiveTensor, &Tensor),
        (alpha, beta): (f64, f64),
    ) -> Result<Self::Output> {
        this.update::<markers::Axpby>([x], &OpParams::Coefficients { alpha, beta })
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &Tensor), ()> for primitives::CopyFrom {
    type Output = ();

    fn eager(self, (this, x): (&mut ExclusiveTensor, &Tensor), (): ()) -> Result<Self::Output> {
        this.update::<markers::CopyFrom>([x], &OpParams::None)
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &mut ExclusiveTensor), (f64, f64)> for primitives::Rotate {
    type Output = ();

    fn eager(
        self,
        (this, y): (&mut ExclusiveTensor, &mut ExclusiveTensor),
        (c, s): (f64, f64),
    ) -> Result<Self::Output> {
        this.update::<markers::Rotate>(y, &OpParams::Rotation { c, s })
    }
}

impl PrimitiveOp<(&mut ExclusiveTensor, &mut ExclusiveTensor), ()> for primitives::Swap {
    type Output = ();

    fn eager(
        self,
        (this, y): (&mut ExclusiveTensor, &mut ExclusiveTensor),
        (): (),
    ) -> Result<Self::Output> {
        this.update::<markers::Swap>(y, &OpParams::None)
    }
}
