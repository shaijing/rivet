//! Differentiate AX=B without propagating through pivot decisions.
//! The tensor entry point handles transpose, vector promotion and broadcasts.
use super::Context;
use crate::autograd::{
    VjpRule,
    graph::{Node, SavedTensor},
    inspection::saved_bytes,
};
use crate::{Error, Result, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum DenseRule {
    Solve {
        matrix: Arc<SavedTensor>,
        solution: Option<Arc<SavedTensor>>,
        coordinates: Option<Arc<[Tensor; 2]>>,
    },
    Determinant {
        matrix: Arc<SavedTensor>,
        det: Option<Arc<SavedTensor>>,
        minors: bool,
    },
}

impl Tensor {
    pub(crate) fn record_linear_solve(
        self,
        a: &Self,
        b: &Self,
        coordinates: Option<(&Self, &Self)>,
    ) -> Result<Self> {
        self.record_with_output([a, b], |y| {
            Ok(VjpRule::Dense(DenseRule::Solve {
                coordinates: coordinates.map(|(r, c)| Arc::new([r.clone(), c.clone()])),
                matrix: a.save_value("solve")?,
                solution: a
                    .requires_grad()
                    .then(|| y.save_value("solve"))
                    .transpose()?,
            }))
        })
    }

    pub(crate) fn record_determinant(self, a: &Self, log: bool, minors: bool) -> Result<Self> {
        self.record_with_output([a], |y| {
            Ok(VjpRule::Dense(DenseRule::Determinant {
                matrix: a.save_value(if log { "slogdet" } else { "det" })?,
                det: (!log && !minors).then(|| y.save_value("det")).transpose()?,
                minors,
            }))
        })
    }
}

fn expand(v: &Tensor) -> Result<Tensor> {
    v.unsqueeze(v.rank())?.unsqueeze(v.rank() + 1)
}

fn cofactors(a: &Tensor) -> Result<Tensor> {
    let batch = a.rank() - 2;
    let n = a.dims()[batch];
    if n == 0 {
        return a.zeros_like();
    }
    if n == 1 {
        return a.ones_like();
    }
    let indices = (0..n)
        .map(|skip| {
            Tensor::from_exact_iter(
                (0..n - 1).map(|i| (i + usize::from(i >= skip)) as i64),
                n - 1,
                a.device(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut terms = Vec::with_capacity(n * n);
    for (i, rows) in indices.iter().enumerate() {
        let selected = a.index_select(rows, batch)?;
        for (j, cols) in indices.iter().enumerate() {
            let minor = selected.index_select(cols, batch + 1)?.det()?;
            terms.push(if (i + j) % 2 == 0 {
                minor
            } else {
                minor.neg()?
            });
        }
    }
    Tensor::stack(&terms.iter().collect::<Vec<_>>(), batch)?.reshape(a.shape())
}

fn solution(ctx: &Context<'_>, x: &Option<Arc<SavedTensor>>) -> Result<Tensor> {
    ctx.output(x.as_deref().ok_or(Error::InvalidArgument {
        op: "solve",
        reason: "missing saved solution",
    })?)
}

fn determinant_gradient(
    ctx: &Context<'_>,
    a: &Tensor,
    det: &Option<Arc<SavedTensor>>,
    minors: bool,
) -> Result<Tensor> {
    if minors {
        return cofactors(a);
    }
    if det.is_some() && a.dims()[a.rank() - 1] == 1 {
        return a.ones_like();
    }
    let inverse_t = a.inverse()?.t()?;
    if let Some(y) = det {
        inverse_t.broadcast_mul(&expand(&ctx.output(y)?)?)
    } else {
        Ok(inverse_t)
    }
}

impl DenseRule {
    pub(in crate::autograd) fn push(
        &self,
        node: &Node,
        position: usize,
        d: &Tensor,
    ) -> Result<Tensor> {
        let ctx = Context(node, false);
        match self {
            Self::Solve {
                matrix,
                solution: x,
                coordinates,
            } => {
                let a = ctx.input(matrix, 0)?;
                let solve = |b: &Tensor| match coordinates.as_deref() {
                    Some([rows, cols]) => a.solve_coordinates(rows, cols, b),
                    None => a.solve(b),
                };
                if position == 1 {
                    return solve(d);
                }
                let x = solution(&ctx, x)?;
                let product = match coordinates.as_deref() {
                    Some([rows, cols]) => {
                        let terms = d.unsqueeze(1)?.broadcast_mul(&x.index_select(cols, 0)?)?;
                        x.zeros_like()?.index_add(rows, &terms, 0)?
                    }
                    None => d.broadcast_matmul(&x)?,
                };
                solve(&product.neg()?)
            }
            Self::Determinant {
                matrix,
                det,
                minors,
            } => {
                let a = ctx.input(matrix, 0)?;
                determinant_gradient(&ctx, &a, det, *minors)?
                    .mul(d)?
                    .sum_dims(&[-2, -1], false)
            }
        }
    }
    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Solve {
                matrix,
                solution: x,
                coordinates,
            } => {
                let a = ctx.input(matrix, 0)?;
                let db = match coordinates.as_deref() {
                    Some([rows, cols]) => a.solve_coordinates(cols, rows, grad)?,
                    None => a.t()?.solve(grad)?,
                };
                if position == 1 {
                    return Ok(db);
                }
                let x = solution(ctx, x)?;
                match coordinates.as_deref() {
                    Some([rows, cols]) => db
                        .index_select(rows, 0)?
                        .mul(&x.index_select(cols, 0)?)?
                        .sum(1)?
                        .neg(),
                    None => db.broadcast_matmul(&x.t()?)?.neg(),
                }
            }
            Self::Determinant {
                matrix,
                det,
                minors,
            } => {
                let a = ctx.input(matrix, 0)?;
                determinant_gradient(ctx, &a, det, *minors)?.broadcast_mul(&expand(grad)?)
            }
        }
    }
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        match self {
            Self::Solve {
                matrix,
                solution,
                coordinates,
            } => {
                let bytes = saved_bytes([Some(matrix), solution.as_deref()]);
                match coordinates.as_deref() {
                    Some([r, c]) => (
                        "sparse_solve",
                        bytes
                            .saturating_add(r.storage_bytes())
                            .saturating_add(c.storage_bytes()),
                    ),
                    None => ("solve", bytes),
                }
            }
            Self::Determinant {
                matrix,
                det,
                minors,
            } => (
                if det.is_some() || *minors {
                    "det"
                } else {
                    "slogdet"
                },
                saved_bytes([Some(matrix), det.as_deref()]),
            ),
        }
    }
}
