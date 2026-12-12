//! Structured products and solves. Matrix views promote vector operands and
//! broadcast batches before recording. The view rules reverse those steps.
use super::Context;
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::{DType, Error, MatrixSide, Result, Tensor, TriangularOptions};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
enum Operation {
    Triangular(TriangularOptions),
    Solve(TriangularOptions),
    Symmetric { upper: bool, side: MatrixSide },
    Cross(usize),
}

impl Operation {
    fn name(self) -> &'static str {
        match self {
            Self::Triangular(_) => "triangular_matmul",
            Self::Solve(_) => "triangular_solve",
            Self::Symmetric { .. } => "symmetric_matmul",
            Self::Cross(_) => "cross",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct StructuredRule {
    op: Operation,
    left: Option<Arc<SavedTensor>>,
    // A multiplication needs its RHS, a solve needs the solution itself.
    factor: Option<Arc<SavedTensor>>,
}

impl Tensor {
    pub(crate) fn record_triangular(
        self,
        a: &Self,
        b: &Self,
        options: TriangularOptions,
        solve: bool,
    ) -> Result<Self> {
        let op = if solve {
            Operation::Solve(options)
        } else {
            Operation::Triangular(options)
        };
        self.record_structured(a, b, op)
    }

    pub(crate) fn record_symmetric(
        self,
        a: &Self,
        b: &Self,
        upper: bool,
        side: MatrixSide,
    ) -> Result<Self> {
        self.record_structured(a, b, Operation::Symmetric { upper, side })
    }

    pub(crate) fn record_cross(self, a: &Self, b: &Self, dim: usize) -> Result<Self> {
        self.record_structured(a, b, Operation::Cross(dim))
    }

    fn record_structured(self, a: &Self, b: &Self, op: Operation) -> Result<Self> {
        self.record_with_output([a, b], |result| {
            let solve = matches!(op, Operation::Solve(_));
            let left = (solve || b.requires_grad())
                .then(|| a.save_value(op.name()))
                .transpose()?;
            let factor = if !a.requires_grad() {
                None
            } else if solve {
                Some(result.save_value(op.name())?)
            } else if a.id() == b.id() {
                left.clone()
            } else {
                Some(b.save_value(op.name())?)
            };
            Ok(VjpRule::Structured(StructuredRule { op, left, factor }))
        })
    }

    // Only the internal accumulation cast participates in reverse mode.
    // Explicit public to_dtype calls retain their existing guard.
    pub(crate) fn covariance_cast(&self, dtype: DType) -> Result<Self> {
        super::normalization::cast(self, dtype)
    }
}

/// Combine mirrored entries once and keep the stored diagonal exactly once.
pub(super) fn symmetric_projection(v: &Tensor, upper: bool) -> Result<Tensor> {
    if upper {
        v.triu(0)?.add(&v.t()?.triu(1)?)
    } else {
        v.tril(0)?.add(&v.t()?.tril(-1)?)
    }
}

fn matrix_gradient(grad: &Tensor, rhs: &Tensor, side: MatrixSide) -> Result<Tensor> {
    match side {
        MatrixSide::Left => grad.broadcast_matmul(&rhs.t()?),
        MatrixSide::Right => rhs.t()?.broadcast_matmul(grad),
    }
}

fn triangular_projection(v: Tensor, o: TriangularOptions) -> Result<Tensor> {
    let raw = if o.transpose { v.t()? } else { v };
    stored_triangle(&raw, o)
}

fn stored_triangle(raw: &Tensor, o: TriangularOptions) -> Result<Tensor> {
    let skip = isize::from(o.unit_diagonal);
    if o.upper {
        raw.triu(skip)
    } else {
        raw.tril(-skip)
    }
}

// A unit diagonal is constant. Its tangent must be zero, including
// when the caller places nonfinite data in ignored storage.
fn triangular_action(d: &Tensor, rhs: &Tensor, o: TriangularOptions) -> Result<Tensor> {
    if d.rank() == 2 && !o.unit_diagonal {
        return d.triangular_matmul_with_options(rhs, o);
    }
    let raw = stored_triangle(d, o)?;
    let matrix = if o.transpose { raw.t()? } else { raw };
    match o.side {
        MatrixSide::Left => matrix.broadcast_matmul(rhs),
        MatrixSide::Right => rhs.broadcast_matmul(&matrix),
    }
}

fn solve(matrix: &Tensor, rhs: &Tensor, o: TriangularOptions) -> Result<Tensor> {
    if matrix.rank() == 2 {
        matrix.triangular_solve_with_options(rhs, o)
    } else {
        matrix.batch_triangular_solve(rhs, o)
    }
}

impl StructuredRule {
    pub(in crate::autograd) fn push(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
        d: &Tensor,
        _shape: &crate::Shape,
    ) -> Result<Tensor> {
        let ctx = Context(node, false);
        let missing = || Error::InvalidArgument {
            op: self.op.name(),
            reason: "missing saved structured operand",
        };
        if let Operation::Solve(o) = self.op {
            // M dX = dB - dM X, or dX M = dB - X dM. The outer
            // trace needs both the original matrix and the solution.
            let matrix = ctx.input(self.left.as_deref().ok_or_else(missing)?, 0)?;
            let perturbation;
            let rhs = if position == 0 {
                let solution = ctx.output(self.factor.as_deref().ok_or_else(missing)?)?;
                perturbation = triangular_action(d, &solution, o)?.neg()?;
                &perturbation
            } else {
                d
            };
            return solve(&matrix, rhs, o);
        }
        let saved = if position == 0 {
            &self.factor
        } else {
            &self.left
        };
        let other = ctx.input(saved.as_deref().ok_or_else(missing)?, 1 - position)?;
        let (a, b) = if position == 0 {
            (d, &other)
        } else {
            (&other, d)
        };
        match self.op {
            Operation::Cross(dim) => a.cross(b, dim),
            Operation::Symmetric { upper, side } => a.symmetric_matmul_with_side(b, upper, side),
            Operation::Triangular(o) if position == 0 => triangular_action(a, b, o),
            Operation::Triangular(o) => a.triangular_matmul_with_options(b, o),
            Operation::Solve(_) => unreachable!("solves use the saved output"),
        }
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        let missing = || Error::InvalidArgument {
            op: self.op.name(),
            reason: "missing saved structured operand",
        };
        if let Operation::Solve(o) = self.op {
            let matrix = ctx.input(self.left.as_deref().ok_or_else(missing)?, 0)?;
            let adjoint = TriangularOptions {
                transpose: !o.transpose,
                ..o
            };
            let db = solve(&matrix, grad, adjoint)?;
            if position == 1 {
                return Ok(db);
            }
            // For M X = B: dM = -dB X^T. For X M = B: dM = -X^T dB.
            // Reattach the solution's outer projection for mixed derivatives.
            let solution = ctx.output(self.factor.as_deref().ok_or_else(missing)?)?;
            return triangular_projection(matrix_gradient(&db, &solution, o.side)?.neg()?, o);
        }
        let saved = if position == 0 {
            &self.factor
        } else {
            &self.left
        };
        let other = ctx.input(saved.as_deref().ok_or_else(missing)?, 1 - position)?;
        match (self.op, position) {
            (Operation::Symmetric { upper, side }, 0) => {
                symmetric_projection(&matrix_gradient(grad, &other, side)?, upper)
            }
            (Operation::Symmetric { upper, side }, _) => {
                other.symmetric_matmul_with_side(grad, upper, side)
            }
            (Operation::Triangular(o), 0) => {
                triangular_projection(matrix_gradient(grad, &other, o.side)?, o)
            }
            (Operation::Triangular(o), _) => other.triangular_matmul_with_options(
                grad,
                TriangularOptions {
                    transpose: !o.transpose,
                    ..o
                },
            ),
            (Operation::Cross(dim), 0) => other.cross(grad, dim),
            (Operation::Cross(dim), _) => grad.cross(&other, dim),
            (Operation::Solve(_), _) => unreachable!("solves use the saved output"),
        }
    }
}

impl StructuredRule {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        (
            self.op.name(),
            saved_bytes([self.left.as_deref(), self.factor.as_deref()]),
        )
    }
}
