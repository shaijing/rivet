//! Explicit vector/matrix RHS APIs over the existing typed batch boundaries.

use super::*;

impl Tensor {
    /// Computes op(A)*x for op(A)=[...,M,K] and x=[...,K], broadcasting leading
    /// dimensions. transpose swaps A's last two axes before multiplication.
    /// CPU F32/F64 only; the result has shape [...,M].
    pub fn batch_mv(&self, x: &Self, transpose: bool) -> Result<Self> {
        let _scope = super::defs::BatchMv.enter();
        crate::tensor::ops::special::output::<markers::BatchMv>(
            &[self, x],
            &OpParams::Transpose(transpose),
        )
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
        let _scope = super::defs::BatchAddmv.enter();
        crate::tensor::ops::special::output::<markers::BatchAddmv>(
            &[self, a, x],
            &OpParams::BatchAddmv {
                alpha,
                beta,
                transpose,
            },
        )
    }

    /// Solves op(A)*X=B (Left) or X*op(A)=B (Right) with broadcast batch axes.
    /// A=[...,N,N]; matrix B=[...,N,R] on the left or [...,R,N] on the right.
    /// Triangle selection precedes transpose; unit diagonal values are ignored.
    /// A zero diagonal reports BatchedSingularMatrix with a flattened batch index.
    pub fn batch_triangular_solve(&self, rhs: &Self, options: TriangularOptions) -> Result<Self> {
        let _scope = super::defs::BatchTriangularSolve.enter();
        crate::tensor::ops::special::output::<markers::BatchTriangularSolve>(
            &[self, rhs],
            &OpParams::Triangular { options },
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
        let _scope = super::defs::BatchTriangularSolveVector.enter();
        crate::tensor::ops::special::output::<markers::BatchTriangularSolveVector>(
            &[self, rhs],
            &OpParams::Triangular { options },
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
        let _scope = super::defs::BatchAddmvInPlace.enter();
        self.update::<markers::BatchAddmvInPlace>(
            [a, x],
            &OpParams::BatchAddmv {
                alpha,
                beta,
                transpose,
            },
        )
    }

    /// Solves a matrix RHS in place, treating self as B. A may broadcast to
    /// the existing batch shape; the destination cannot expand. All diagonals
    /// are checked before writing, including those in later logical batches.
    pub fn batch_triangular_solve(&mut self, a: &Tensor, options: TriangularOptions) -> Result<()> {
        let _scope = super::defs::BatchTriangularSolveInPlace.enter();
        self.update::<markers::BatchTriangularSolveInPlace>([a], &OpParams::Triangular { options })
    }

    /// In-place vector RHS solve. self=[...,N]; A broadcasts to its batch axes.
    /// Supports offset views, but requires contiguous exclusive output storage.
    pub fn batch_triangular_solve_vector(
        &mut self,
        a: &Tensor,
        options: TriangularOptions,
    ) -> Result<()> {
        let _scope = super::defs::BatchTriangularSolveVectorInPlace.enter();
        self.update::<markers::BatchTriangularSolveVectorInPlace>(
            [a],
            &OpParams::Triangular { options },
        )
    }
}
