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
        Self::apply_one(
            OpId::SymmetricRank1Update,
            &[self, x],
            &OpParams::RankUpdate { alpha, beta, upper },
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
        Self::apply_one(
            OpId::SymmetricRank2Update,
            &[self, x, y],
            &OpParams::RankUpdate { alpha, beta, upper },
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
        Self::apply_one(
            OpId::GramUpdate,
            &[self, a],
            &OpParams::GramUpdate {
                transpose,
                alpha,
                beta,
                upper,
            },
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
        Self::apply_one(
            OpId::SymmetricRank2kUpdate,
            &[self, a, b],
            &OpParams::GramUpdate {
                transpose,
                alpha,
                beta,
                upper,
            },
        )
    }

    /// Adds a matrix product per broadcast batch. The addend must exactly
    /// match the resulting batch shape; no addend broadcasting occurs.
    pub fn baddbmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        Self::apply_one(
            OpId::Baddbmm,
            &[self, a, b],
            &OpParams::Coefficients { alpha, beta },
        )
    }

    /// Adds the sum of all products across the broadcast batch dimensions.
    /// Writes every product directly into one matrix allocation.
    pub fn addbmm(&self, a: &Self, b: &Self, alpha: f64, beta: f64) -> Result<Self> {
        Self::apply_one(
            OpId::Addbmm,
            &[self, a, b],
            &OpParams::Coefficients { alpha, beta },
        )
    }

    /// Computes A*B or B*A using the chosen triangle of symmetric A=self.
    pub fn symmetric_matmul_with_side(
        &self,
        rhs: &Self,
        upper: bool,
        side: MatrixSide,
    ) -> Result<Self> {
        Self::apply_one(
            OpId::SymmetricMatmulWithSide,
            &[self, rhs],
            &OpParams::Symmetric { upper, side },
        )
    }

    /// Left-side triangular multiplication; unused triangle is ignored.
    pub fn triangular_matmul(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        Self::apply_one(
            OpId::TriangularMatmul,
            &[self, rhs],
            &OpParams::Triangle {
                upper,
                unit_diagonal,
            },
        )
    }

    pub fn triangular_matmul_with_options(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        Self::apply_one(
            OpId::TriangularMatmulWithOptions,
            &[self, rhs],
            &OpParams::Triangular { options },
        )
    }

    /// Left-side triangular matrix-vector product, using TRMV when possible.
    pub fn triangular_mv(&self, rhs: &Self, upper: bool, unit_diagonal: bool) -> Result<Self> {
        Self::apply_one(
            OpId::TriangularMv,
            &[self, rhs],
            &OpParams::Triangle {
                upper,
                unit_diagonal,
            },
        )
    }

    /// Solves op(A)*X=B or X*op(A)=B. Triangle refers to A before
    /// transposition. A vector RHS is supported for left-side solves.
    pub fn triangular_solve_with_options(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        Self::apply_one(
            OpId::TriangularSolveWithOptions,
            &[self, rhs],
            &OpParams::Triangular { options },
        )
    }

    /// Makes an independent contiguous copy, optionally transposing and
    /// scaling. A zero coefficient clears the output without reading values.
    pub fn matrix_copy(&self, transpose: bool, alpha: f64) -> Result<Self> {
        Self::apply_one(
            OpId::MatrixCopy,
            &[self],
            &OpParams::MatrixCopy { transpose, alpha },
        )
    }

    /// Returns a flattened logical index. Ties choose the first index;
    /// any NaN chooses the first NaN, consistently across BLAS providers.
    /// Empty tensors are rejected. CPU F32/F64 only.
    pub fn argmax_abs(&self) -> Result<usize> {
        match Self::apply(OpId::ArgMaxAbs, &[self], &OpParams::None)? {
            crate::OpResult::Index(i) => Ok(i),
            _ => Err(crate::Error::UnsupportedBackendOperation { op: "argmax_abs" }),
        }
    }
}

impl ExclusiveTensor {
    pub(super) fn check_peer(&self, x: &Tensor) -> Result<()> {
        if self.dtype != x.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype,
                rhs: x.dtype(),
            });
        }
        if !self.device.same_device(x.device()) {
            return Err(Error::DeviceMismatch);
        }
        Ok(())
    }
    /// Computes beta*self + alpha*A*B per broadcast batch in the existing
    /// contiguous CPU F32/F64 view. Its shape must exactly match the result.
    /// Zero coefficients ignore operand values, including NaNs.
    pub fn baddbmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        self.check_peer(a)?;
        self.check_peer(b)?;
        dispatch_exclusive!(
            self,
            "baddbmm",
            update_batch,
            self,
            a,
            b,
            alpha,
            beta,
            false
        )
    }

    /// Adds the ordered sum of broadcast batch products into this contiguous
    /// matrix. beta scales the destination once, before any products are added.
    pub fn addbmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        self.check_peer(a)?;
        self.check_peer(b)?;
        dispatch_exclusive!(self, "addbmm", update_batch, self, a, b, alpha, beta, true)
    }

    /// Overwrites this contiguous matrix with A*A^T, or A^T*A when transpose
    /// is true. Existing destination values are ignored, including NaNs.
    pub fn gram(&mut self, a: &Tensor, transpose: bool) -> Result<()> {
        self.check_peer(a)?;
        dispatch_exclusive!(self, "gram", update_gram, self, a, transpose)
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
        self.check_peer(a)?;
        dispatch_exclusive!(
            self,
            "gram_update",
            update_rank,
            self,
            a,
            None,
            RankOptions {
                kind: RankUpdate::Gram,
                transpose,
                upper,
                alpha,
                beta
            }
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
        self.check_peer(x)?;
        dispatch_exclusive!(
            self,
            "symmetric_rank1_update",
            update_rank,
            self,
            x,
            None,
            RankOptions {
                kind: RankUpdate::One,
                transpose: false,
                upper,
                alpha,
                beta
            }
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
        self.check_peer(x)?;
        self.check_peer(y)?;
        dispatch_exclusive!(
            self,
            "symmetric_rank2_update",
            update_rank,
            self,
            x,
            Some(y),
            RankOptions {
                kind: RankUpdate::Two,
                transpose: false,
                upper,
                alpha,
                beta
            }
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
        self.check_peer(a)?;
        self.check_peer(b)?;
        dispatch_exclusive!(
            self,
            "symmetric_rank2k_update",
            update_rank,
            self,
            a,
            Some(b),
            RankOptions {
                kind: RankUpdate::TwoK,
                transpose,
                upper,
                alpha,
                beta
            }
        )
    }

    /// Updates an exclusive contiguous matrix without allocating an output.
    pub fn addmm(&mut self, a: &Tensor, b: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        self.check_peer(a)?;
        self.check_peer(b)?;
        dispatch_exclusive!(self, "addmm", update_mm, self, a, b, alpha, beta)
    }
    /// Updates an exclusive contiguous vector without allocating an output.
    pub fn addmv(&mut self, a: &Tensor, x: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        self.check_peer(a)?;
        self.check_peer(x)?;
        dispatch_exclusive!(self, "addmv", update_mv, self, a, x, alpha, beta)
    }
    /// Computes beta*self + alpha*x*y^T in the existing allocation.
    pub fn addr(&mut self, x: &Tensor, y: &Tensor, alpha: f64, beta: f64) -> Result<()> {
        self.check_peer(x)?;
        self.check_peer(y)?;
        dispatch_exclusive!(self, "addr", update_outer, self, x, y, alpha, beta)
    }
    /// Fused self <- alpha*x + beta*self. Zero coefficients ignore their
    /// operand values, including NaNs. Exact peer shapes are required.
    pub fn axpby(&mut self, alpha: f64, x: &Tensor, beta: f64) -> Result<()> {
        self.apply(
            OpId::Axpby,
            crate::ExclusiveOperand::Read(x),
            &OpParams::Coefficients { alpha, beta },
        )
    }

    /// Copies a matching tensor's logical values into the existing view.
    pub fn copy_from(&mut self, x: &Tensor) -> Result<()> {
        self.apply(
            OpId::CopyFrom,
            crate::ExclusiveOperand::Read(x),
            &OpParams::None,
        )
    }

    /// Applies x'=c*x+s*y and y'=c*y-s*x to two separate exclusive views.
    pub fn rotate(&mut self, y: &mut Self, c: f64, s: f64) -> Result<()> {
        self.apply(
            OpId::Rotate,
            crate::ExclusiveOperand::Write(y),
            &OpParams::Rotation { c, s },
        )
    }

    pub fn swap(&mut self, y: &mut Self) -> Result<()> {
        self.apply(
            OpId::Swap,
            crate::ExclusiveOperand::Write(y),
            &OpParams::None,
        )
    }
}

/// Constructs a Givens rotation: returns (c,s,r) with c*a+s*b=r and
/// c*b-s*a=0. Rejects nonfinite inputs; intermediate scaling avoids overflow.
pub fn givens_rotation(a: f64, b: f64) -> Option<(f64, f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    Some(crate::backend::native::dispatch::linear::givens(a, b))
}
