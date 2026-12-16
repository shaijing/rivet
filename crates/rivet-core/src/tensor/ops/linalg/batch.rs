//! Explicit vector/matrix RHS APIs over the existing typed batch boundaries.

use super::*;

impl Tensor {
    /// Computes op(A)*x for op(A)=[...,M,K] and x=[...,K], broadcasting leading
    /// dimensions. transpose swaps A's last two axes before multiplication.
    /// CPU F32/F64 only; the result has shape [...,M].
    pub fn batch_mv(&self, x: &Self, transpose: bool) -> Result<Self> {
        Self::apply_one(OpId::BatchMv, &[self, x], &OpParams::Transpose(transpose))
    }

    pub(crate) fn run_batch_mv(&self, x: &Self, transpose: bool) -> Result<Self> {
        self.check_linear_peer(x)?;
        dispatch!(self, "batch_mv", mv, self, x, None, transpose, 1.0, 0.0)
    }

    /// Computes beta*self + alpha*op(A)*x per broadcast batch. The addend must
    /// have the exact [...,M] result shape. Zero coefficients ignore NaNs.
    pub fn batch_addmv(
        &self,
        a: &Self,
        x: &Self,
        alpha: f64,
        beta: f64,
        transpose: bool,
    ) -> Result<Self> {
        Self::apply_one(
            OpId::BatchAddmv,
            &[self, a, x],
            &OpParams::BatchAddmv {
                alpha,
                beta,
                transpose,
            },
        )
    }

    pub(crate) fn run_batch_addmv(
        &self,
        a: &Self,
        x: &Self,
        alpha: f64,
        beta: f64,
        transpose: bool,
    ) -> Result<Self> {
        self.check_linear_peer(a)?;
        self.check_linear_peer(x)?;
        dispatch!(
            self,
            "batch_addmv",
            mv,
            a,
            x,
            Some(self),
            transpose,
            alpha,
            beta
        )
    }

    /// Solves op(A)*X=B (Left) or X*op(A)=B (Right) with broadcast batch axes.
    /// A=[...,N,N]; matrix B=[...,N,R] on the left or [...,R,N] on the right.
    /// Triangle selection precedes transpose; unit diagonal values are ignored.
    /// A zero diagonal reports BatchedSingularMatrix with a flattened batch index.
    pub fn batch_triangular_solve(&self, rhs: &Self, options: TriangularOptions) -> Result<Self> {
        Self::apply_one(
            OpId::BatchTriangularSolve,
            &[self, rhs],
            &OpParams::Triangular { options },
        )
    }

    pub(crate) fn run_batch_triangular_solve(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        dispatch!(
            self,
            "batch_triangular_solve",
            solve_result,
            self,
            rhs,
            options,
            false
        )
    }

    /// Vector RHS version of batch_triangular_solve: rhs=[...,N], result=[...,N].
    /// Right-side solves interpret these as row vectors. This explicit method
    /// avoids ambiguity between a matrix RHS and a batch of vectors.
    pub fn batch_triangular_solve_vector(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        Self::apply_one(
            OpId::BatchTriangularSolveVector,
            &[self, rhs],
            &OpParams::Triangular { options },
        )
    }

    pub(crate) fn run_batch_triangular_solve_vector(
        &self,
        rhs: &Self,
        options: TriangularOptions,
    ) -> Result<Self> {
        self.check_linear_peer(rhs)?;
        dispatch!(
            self,
            "batch_triangular_solve_vector",
            solve_result,
            self,
            rhs,
            options,
            true
        )
    }
}

impl ExclusiveTensor {
    /// Updates an existing contiguous [...,M] CPU F32/F64 destination with
    /// beta*self + alpha*op(A)*x. Inputs broadcast; the output shape is exact.
    pub fn batch_addmv(
        &mut self,
        a: &Tensor,
        x: &Tensor,
        alpha: f64,
        beta: f64,
        transpose: bool,
    ) -> Result<()> {
        self.check_peer(a)?;
        self.check_peer(x)?;
        dispatch_exclusive!(
            self,
            "batch_addmv",
            mv_into,
            self,
            a,
            x,
            alpha,
            beta,
            transpose
        )
    }

    /// Solves a matrix RHS in place, treating self as B. A may broadcast to
    /// the existing batch shape; the destination cannot expand. All diagonals
    /// are checked before writing, including those in later logical batches.
    pub fn batch_triangular_solve(&mut self, a: &Tensor, options: TriangularOptions) -> Result<()> {
        self.check_peer(a)?;
        dispatch_exclusive!(
            self,
            "batch_triangular_solve",
            solve_owned,
            self,
            a,
            options,
            false
        )
    }

    /// In-place vector RHS solve. self=[...,N]; A broadcasts to its batch axes.
    /// Supports offset views, but requires contiguous exclusive output storage.
    pub fn batch_triangular_solve_vector(
        &mut self,
        a: &Tensor,
        options: TriangularOptions,
    ) -> Result<()> {
        self.check_peer(a)?;
        dispatch_exclusive!(
            self,
            "batch_triangular_solve_vector",
            solve_owned,
            self,
            a,
            options,
            true
        )
    }
}
