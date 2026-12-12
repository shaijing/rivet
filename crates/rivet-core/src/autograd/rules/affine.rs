//! Fused matrix kernels keep their original forward path. The reverse
//! expressions use differentiable products and the forward broadcast views.
use super::{Context, structured::symmetric_projection};
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::{CpuStorageRef, DType, Result, Shape, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum AffineRule {
    MatrixCopy {
        transpose: bool,
        alpha: f64,
    },
    RankPair {
        factors: [Option<Arc<SavedTensor>>; 2],
        transpose: bool,
        upper: bool,
        alpha: f64,
        beta: f64,
    },
    Product {
        lhs: Option<Arc<SavedTensor>>,
        rhs: Option<Arc<SavedTensor>>,
        alpha: f64,
        beta: f64,
        column: bool,
    },
    Gram {
        input: Option<Arc<SavedTensor>>,
        transpose: bool,
        upper: bool,
        alpha: f64,
        beta: f64,
    },
    // Preserve edge identities without retaining ignored NaN/Inf payloads.
    Inactive {
        shapes: Box<[Shape]>,
        beta: f64,
        upper: Option<bool>,
    },
}

// Match the forward kernels, including coefficients that round to zero.
fn coefficient(x: &Tensor, value: f64) -> f64 {
    if x.dtype() == DType::F32 {
        f64::from(value as f32)
    } else {
        value
    }
}

// Save only the opposite operand for each active position. A repeated
// handle still has two edges but requires only one snapshot.
fn saved_pair(a: &Tensor, b: &Tensor, op: &'static str) -> Result<[Option<Arc<SavedTensor>>; 2]> {
    let lhs = b
        .requires_grad()
        .then(|| a.save_product_operand(op, None))
        .transpose()?;
    let rhs = if a.id() == b.id() {
        lhs.clone()
    } else {
        a.requires_grad()
            .then(|| b.save_product_operand(op, lhs.as_ref()))
            .transpose()?
    };
    Ok([lhs, rhs])
}

impl Tensor {
    pub(crate) fn record_matrix_copy(self, x: &Self, transpose: bool, alpha: f64) -> Result<Self> {
        self.record([x], || {
            Ok(VjpRule::Affine(AffineRule::MatrixCopy {
                transpose,
                alpha: coefficient(x, alpha),
            }))
        })
    }

    pub(crate) fn record_rank_pair(
        self,
        add: &Self,
        a: &Self,
        b: &Self,
        transpose: bool,
        upper: bool,
        (alpha, beta): (f64, f64),
    ) -> Result<Self> {
        self.record([a, b, add], || {
            let alpha = coefficient(a, alpha);
            let beta = coefficient(a, beta);
            if alpha == 0. || a.elem_count() == 0 {
                return Ok(VjpRule::Affine(AffineRule::Inactive {
                    shapes: Box::new([a.shape().clone(), b.shape().clone()]),
                    beta,
                    upper: Some(upper),
                }));
            }
            let op = if a.rank() == 1 {
                "symmetric_rank2_update"
            } else {
                "symmetric_rank2k_update"
            };
            Ok(VjpRule::Affine(AffineRule::RankPair {
                factors: saved_pair(a, b, op)?,
                transpose,
                upper,
                alpha,
                beta,
            }))
        })
    }

    #[inline]
    pub(crate) fn record_affine_product(
        self,
        add: Option<&Self>,
        a: &Self,
        b: &Self,
        (alpha, beta): (f64, f64),
        column: bool,
        op: &'static str,
    ) -> Result<Self> {
        let rule = || {
            let alpha = coefficient(a, alpha);
            let beta = coefficient(a, beta);
            if alpha == 0. || a.elem_count() == 0 || b.elem_count() == 0 {
                return Ok(VjpRule::Affine(AffineRule::Inactive {
                    shapes: Box::new([a.shape().clone(), b.shape().clone()]),
                    beta,
                    upper: None,
                }));
            }
            let [lhs, rhs] = saved_pair(a, b, op)?;
            Ok(VjpRule::Affine(AffineRule::Product {
                lhs,
                rhs,
                alpha,
                beta,
                column,
            }))
        };
        match add {
            Some(c) => self.record([a, b, c], rule),
            None => self.record([a, b], rule),
        }
    }

    #[inline]
    pub(crate) fn record_gram(
        self,
        x: &Self,
        add: Option<&Self>,
        transpose: bool,
        upper: bool,
        (alpha, beta): (f64, f64),
    ) -> Result<Self> {
        let rule = || {
            let alpha = coefficient(x, alpha);
            let beta = coefficient(x, beta);
            if alpha == 0. || x.elem_count() == 0 {
                return Ok(VjpRule::Affine(AffineRule::Inactive {
                    shapes: Box::new([x.shape().clone()]),
                    beta,
                    upper: Some(upper),
                }));
            }
            let op = if add.is_some() { "gram_update" } else { "gram" };
            let input = x
                .requires_grad()
                .then(|| x.save_product_operand(op, None))
                .transpose()?;
            Ok(VjpRule::Affine(AffineRule::Gram {
                input,
                transpose,
                upper,
                alpha,
                beta,
            }))
        };
        match add {
            Some(c) => self.record([x, c], rule),
            None => self.record([x], rule),
        }
    }
}

fn scaled(value: Tensor, factor: f64) -> Result<Tensor> {
    match factor {
        0. => value.zeros_like(),
        1. => Ok(value),
        _ => value.affine(factor, 0.),
    }
}

// For a very large or small coefficient, multiply it into an oppositely
// scaled cotangent before the contraction. Otherwise the product may have
// already rounded to zero or infinity when the coefficient is applied.
fn prescale(g: &Tensor, alpha: f64) -> Result<Option<Tensor>> {
    let magnitude = alpha.abs();
    let eps = if g.dtype() == DType::F32 {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };
    if !alpha.is_finite() || (eps..=eps.recip()).contains(&magnitude) {
        return Ok(None);
    }
    let max = g.with_cpu_storage_inner(|storage, layout| {
        Ok(match storage {
            CpuStorageRef::F32(v) => {
                f64::from(layout.strided_index().fold(0f32, |m, i| m.max(v[i].abs())))
            }
            CpuStorageRef::F64(v) => layout.strided_index().fold(0f64, |m, i| m.max(v[i].abs())),
            _ => unreachable!("floating-point cotangent"),
        })
    })?;
    if (magnitude < 1. && max > 1.) || (magnitude > 1. && max < 1.) {
        return g.affine(alpha, 0.).map(Some);
    }
    Ok(None)
}

fn gram_product(x: &Tensor, g: &Tensor, transpose: bool) -> Result<Tensor> {
    let multiply = |s: &Tensor| {
        if x.rank() == 1 {
            s.mv(x)
        } else if transpose {
            x.matmul(s)
        } else {
            s.matmul(x)
        }
    };
    let gt = g.t()?;
    let both = g.add(&gt)?;
    let overflow = both.with_cpu_storage_inner(|data, _| {
        Ok(match data {
            CpuStorageRef::F32(v) => v.iter().any(|x| x.is_infinite()),
            CpuStorageRef::F64(v) => v.iter().any(|x| x.is_infinite()),
            _ => unreachable!("floating-point cotangent"),
        })
    })?;
    if overflow {
        // Tiny x can bring both terms into range independently.
        multiply(g)?.add(&multiply(&gt)?)
    } else {
        multiply(&both)
    }
}

fn addend(g: &Tensor, beta: f64, upper: Option<bool>) -> Result<Tensor> {
    if beta == 0. {
        return g.zeros_like();
    }
    let value = scaled(g.clone(), beta)?;
    match upper {
        Some(upper) => symmetric_projection(&value, upper),
        None => Ok(value),
    }
}

// A Gram addend stores only one triangle. Forward propagation mirrors
// its off-diagonal entries, whereas reverse propagation sums both sides.
fn push_addend(d: &Tensor, beta: f64, upper: Option<bool>) -> Result<Tensor> {
    if beta == 0. {
        return d.zeros_like();
    }
    let value = match upper {
        Some(true) => d.triu(0)?.add(&d.triu(1)?.t()?)?,
        Some(false) => d.tril(0)?.add(&d.tril(-1)?.t()?)?,
        None => d.clone(),
    };
    scaled(value, beta)
}

// Each differentiated factor contributes alpha*(d xᵀ + x dᵀ), with
// x the opposite factor. The same action covers a repeated Gram factor.
fn rank_direction(x: &Tensor, d: &Tensor, transpose: bool, alpha: f64) -> Result<Tensor> {
    let prescaled = prescale(d, alpha)?;
    let direction = prescaled.as_ref().unwrap_or(d);
    let term = if x.rank() == 1 {
        direction.outer(x)?
    } else if transpose {
        direction.t()?.matmul(x)?
    } else {
        direction.matmul(&x.t()?)?
    };
    let term = if prescaled.is_some() {
        term
    } else {
        scaled(term, alpha)?
    };
    term.add(&term.t()?)
}

fn rank_adjoint(x: &Tensor, grad: &Tensor, transpose: bool, alpha: f64) -> Result<Tensor> {
    match prescale(grad, alpha)? {
        Some(seed) => gram_product(x, &seed, transpose),
        None => scaled(gram_product(x, grad, transpose)?, alpha),
    }
}

impl AffineRule {
    pub(in crate::autograd) fn push(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
        d: &Tensor,
        shape: &Shape,
    ) -> Result<Tensor> {
        let ctx = Context(node, false);
        let value = match self {
            Self::MatrixCopy { transpose, alpha } => d.matrix_copy(*transpose, *alpha)?,
            Self::RankPair {
                factors,
                transpose,
                upper,
                alpha,
                beta,
            } => {
                if position == 2 {
                    return push_addend(d, *beta, Some(*upper));
                }
                let j = 1 - position;
                let other = ctx.input(factors[j].as_deref().expect("opposite rank operand"), j)?;
                rank_direction(&other, d, *transpose, *alpha)?
            }
            Self::Inactive {
                shapes,
                beta,
                upper,
            } => {
                if position < shapes.len() {
                    Tensor::zeros(shape, d.dtype(), d.device())?
                } else {
                    push_addend(d, *beta, *upper)?
                }
            }
            Self::Product {
                lhs,
                rhs,
                alpha,
                beta,
                column,
            } => {
                if position == 2 {
                    return push_addend(d, *beta, None);
                }
                let saved = if position == 0 { rhs } else { lhs };
                let other = ctx.input(
                    saved.as_deref().expect("opposite product operand"),
                    1 - position,
                )?;
                let prescaled = prescale(d, *alpha)?;
                let alpha = if prescaled.is_some() { 1. } else { *alpha };
                let direction = prescaled.as_ref().unwrap_or(d);
                let (a, b) = if position == 0 {
                    (direction, &other)
                } else {
                    (&other, direction)
                };
                // Broadcast and transpose views have already expanded the two
                // factors. Only batch_mv removes its promoted column here.
                if a.rank() == 1 {
                    scaled(a.outer(b)?, alpha)?
                } else if *column {
                    scaled(a.broadcast_matmul(b)?.squeeze(shape.rank())?, alpha)?
                } else if shape.rank() == 2 && a.rank() > 2 {
                    // Sum all batch axes without materializing the stack.
                    Tensor::zeros(shape, d.dtype(), d.device())?.addbmm(a, b, alpha, 0.)?
                } else {
                    scaled(a.broadcast_matmul(b)?, alpha)?
                }
            }
            Self::Gram {
                input,
                transpose,
                upper,
                alpha,
                beta,
            } => {
                if position == 1 {
                    return push_addend(d, *beta, Some(*upper));
                }
                let x = ctx.input(input.as_deref().expect("tracked Gram input"), 0)?;
                rank_direction(&x, d, *transpose, *alpha)?
            }
        };
        Ok(value)
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::MatrixCopy { transpose, alpha } => grad.matrix_copy(*transpose, *alpha),
            Self::RankPair {
                factors,
                transpose,
                upper,
                alpha,
                beta,
            } => {
                if position == 2 {
                    return addend(grad, *beta, Some(*upper));
                }
                let j = 1 - position;
                let other = ctx.input(factors[j].as_deref().expect("opposite rank operand"), j)?;
                rank_adjoint(&other, grad, *transpose, *alpha)
            }
            Self::Inactive {
                shapes,
                beta,
                upper,
            } => match shapes.get(position) {
                Some(shape) => Tensor::zeros(shape, grad.dtype(), grad.device()),
                None => addend(grad, *beta, *upper),
            },
            Self::Product {
                lhs,
                rhs,
                alpha,
                beta,
                column,
            } => {
                if position == 2 {
                    return addend(grad, *beta, None);
                }
                let saved = if position == 0 { rhs } else { lhs };
                let other = ctx.input(
                    saved.as_deref().expect("opposite product operand"),
                    1 - position,
                )?;
                // batch_mv promotes the vector to a column before expanding
                // batch axes. Restore that axis on the cotangent as well.
                let prescaled = prescale(grad, *alpha)?;
                let grad = prescaled.as_ref().unwrap_or(grad);
                let promoted;
                let g = if *column {
                    promoted = grad.unsqueeze(grad.rank())?;
                    &promoted
                } else {
                    grad
                };
                let value = if g.rank() == 1 {
                    // Strict addmv has a vector seed and no batch axes.
                    if position == 0 {
                        g.outer(&other)?
                    } else {
                        other.t()?.mv(g)?
                    }
                } else if other.rank() == 1 {
                    // outer and addr use two vectors and a matrix seed.
                    if position == 0 {
                        g.mv(&other)?
                    } else {
                        g.t()?.mv(&other)?
                    }
                } else if position == 0 {
                    // addbmm reduces all batch axes. broadcast_matmul expands
                    // its matrix seed to those axes before contracting.
                    g.broadcast_matmul(&other.t()?)?
                } else {
                    other.t()?.broadcast_matmul(g)?
                };
                if prescaled.is_some() {
                    Ok(value)
                } else {
                    scaled(value, *alpha)
                }
            }
            Self::Gram {
                input,
                transpose,
                upper,
                alpha,
                beta,
            } => {
                if position == 1 {
                    return addend(grad, *beta, Some(*upper));
                }
                let x = ctx.input(input.as_deref().expect("tracked Gram input"), 0)?;
                rank_adjoint(&x, grad, *transpose, *alpha)
            }
        }
    }
}
