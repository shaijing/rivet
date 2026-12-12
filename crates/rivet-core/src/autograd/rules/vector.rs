//! Lp norms and vector normalization. In backward, place the vector axis
//! last so a group is read in logical order regardless of its stride.
use super::{Context, arithmetic::product};
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::utils::ReduceElement;
use crate::tensor::ScaledNorm;
use crate::{DType, Error, Layout, Result, Storage, Tensor, WithDType};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum VectorRule {
    Norm {
        input: Arc<SavedTensor>,
        dim: Option<usize>,
        p: f64,
    },
    Normalize {
        input: Arc<SavedTensor>,
        dim: usize,
        p: f64,
        eps: f64,
    },
    Cosine {
        lhs: Arc<SavedTensor>,
        rhs: Arc<SavedTensor>,
        dim: usize,
        eps: f64,
    },
    Pullback {
        input: Arc<SavedTensor>,
        seed: Option<Arc<SavedTensor>>,
        p: f64,
        kind: Function,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Function {
    Norm,
    Normalize(f64),
    // The cosine seed g*y/max(||y||,eps) is itself the VJP of a
    // norm continued quadratically inside the epsilon ball.
    QuadraticNorm(f64),
}

impl Function {
    fn reduced(self) -> bool {
        !matches!(self, Self::Normalize(_))
    }
}

impl Tensor {
    pub(crate) fn record_vector_norm(
        self,
        x: &Self,
        dim: Option<usize>,
        p: f64,
        op: &'static str,
    ) -> Result<Self> {
        self.record([x], || {
            Ok(VjpRule::Vector(VectorRule::Norm {
                input: x.save_value(op)?,
                dim,
                p,
            }))
        })
    }

    pub(crate) fn record_normalize(self, x: &Self, dim: usize, p: f64, eps: f64) -> Result<Self> {
        self.record([x], || {
            Ok(VjpRule::Vector(VectorRule::Normalize {
                input: x.save_value("normalize")?,
                dim,
                p,
                eps,
            }))
        })
    }

    pub(crate) fn record_cosine(self, x: &Self, y: &Self, dim: usize, eps: f64) -> Result<Self> {
        self.record([x, y], || {
            let lhs = x.save_value("cosine_similarity")?;
            let rhs = if x.id() == y.id() {
                lhs.clone()
            } else {
                y.save_value("cosine_similarity")?
            };
            Ok(VjpRule::Vector(VectorRule::Cosine { lhs, rhs, dim, eps }))
        })
    }
}

impl VectorRule {
    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Norm { input, dim, p } => {
                let x = ctx.input(input, 0)?;
                if let Some(axis) = *dim {
                    let seed = if grad.rank() == x.rank() {
                        grad.squeeze(axis)?
                    } else {
                        grad.clone()
                    };
                    pullback(&x, axis, *p, Function::Norm, &seed)
                } else {
                    pullback(&x.flatten_all()?, 0, *p, Function::Norm, grad)?.reshape(x.shape())
                }
            }
            Self::Normalize { input, dim, p, eps } => pullback(
                &ctx.input(input, 0)?,
                *dim,
                *p,
                Function::Normalize(*eps),
                grad,
            ),
            Self::Cosine { lhs, rhs, dim, eps } => {
                let (a, b) = if position == 0 {
                    (lhs, rhs)
                } else {
                    (rhs, lhs)
                };
                let x = ctx.input(a, position)?;
                let y = ctx.input(b, 1 - position)?;
                let seed = pullback(&y, *dim, 2., Function::QuadraticNorm(*eps), grad)?;
                pullback(&x, *dim, 2., Function::Normalize(*eps), &seed)
            }
            Self::Pullback {
                input,
                seed,
                p,
                kind,
            } => {
                let action = if position == 1 {
                    Action::Push
                } else {
                    Action::Second(
                        seed.as_deref()
                            .expect("input gradient needs the inner seed"),
                    )
                };
                evaluate(&Tensor::from_saved(input)?, grad, *p, *kind, action)
            }
        }
    }
}

// Move the axis with ordinary differentiable views, so the nested rule
// receives canonical [batch..., width] rows and reduced [batch...] seeds.
fn pullback(input: &Tensor, dim: usize, p: f64, kind: Function, grad: &Tensor) -> Result<Tensor> {
    if input.elem_count() == 0 {
        return input.zeros_like();
    }
    let move_axis = dim + 1 != input.rank();
    let x = if move_axis {
        input.movedim(dim as isize, -1)?
    } else {
        input.clone()
    };
    let g = if move_axis && !kind.reduced() {
        grad.movedim(dim as isize, -1)?
    } else {
        grad.clone()
    };
    let result = evaluate(&x, &g, p, kind, Action::Pull)?.record([&x, &g], || {
        Ok(VjpRule::Vector(VectorRule::Pullback {
            input: x.save_value("vector_backward")?,
            seed: x
                .requires_grad()
                .then(|| g.save_value("vector_backward"))
                .transpose()?,
            p,
            kind,
        }))
    })?;
    if move_axis {
        result.movedim(-1, dim as isize)
    } else {
        Ok(result)
    }
}

#[derive(Clone, Copy)]
enum Action<'a> {
    Pull,
    Push,
    Second(&'a SavedTensor),
}

fn evaluate(
    x: &Tensor,
    grad: &Tensor,
    p: f64,
    kind: Function,
    action: Action<'_>,
) -> Result<Tensor> {
    match x.dtype() {
        DType::F32 => rows::<f32>(x, grad, p, kind, action),
        DType::F64 => rows::<f64>(x, grad, p, kind, action),
        dtype => Err(Error::UnsupportedDTypeForOp {
            op: "vector_backward",
            dtype,
        }),
    }
}

#[derive(Clone, Copy)]
struct Lane<'a, T> {
    values: &'a [T],
    base: usize,
    step: usize,
}

impl<T: ReduceElement> Lane<'_, T> {
    fn read(self, i: usize) -> f64 {
        self.values[self.base + i * self.step].to_f64()
    }
}

fn lanes<'a, T>(
    values: &'a [T],
    layout: &'a Layout,
    axis: usize,
) -> impl Iterator<Item = Lane<'a, T>> {
    let step = layout.stride().get(axis).copied().unwrap_or(0);
    layout
        .block_offsets(axis)
        .map(move |base| Lane { values, base, step })
}

fn rows<T: WithDType + ReduceElement>(
    x: &Tensor,
    grad: &Tensor,
    p: f64,
    kind: Function,
    action: Action<'_>,
) -> Result<Tensor> {
    let axis = x.rank() - 1;
    let width = x.dims()[axis];
    let reduced = kind.reduced() && matches!(action, Action::Push);
    let shape = if reduced { &x.dims()[..axis] } else { x.dims() };
    let mut inner = if let Action::Second(seed) = action {
        let Storage::Cpu(data) = seed.storage.as_ref();
        Some(lanes(T::cpu_storage_as_slice(data)?, &seed.layout, axis))
    } else {
        None
    };
    x.with_cpu_storage_inner(|data, layout| {
        let xs = lanes(T::cpu_storage_ref_as_slice(data)?, layout, axis);
        grad.with_cpu_storage_inner(|data, layout| {
            let gs = lanes(T::cpu_storage_ref_as_slice(data)?, layout, axis);
            Tensor::from_exact_writer(shape, x.device(), |out| {
                for (samples, g) in xs.zip(gs) {
                    let h = inner.as_mut().and_then(Iterator::next);
                    let row = Row::new(samples, width, p, kind);
                    row.write(out, g, h, matches!(action, Action::Push))?;
                }
                Ok(())
            })
        })
    })
}

// Write d = max(||x||_p,eps), z = x/d, a = grad d. The slope and the
// denominator stay separate even if d itself exceeds the storage dtype.
struct Row<'a, T> {
    x: Lane<'a, T>,
    width: usize,
    norm: ScaledNorm,
    p: f64,
    kind: Function,
    ties: f64,
}

impl<'a, T: WithDType + ReduceElement> Row<'a, T> {
    fn new(x: Lane<'a, T>, width: usize, p: f64, kind: Function) -> Self {
        let norm = ScaledNorm::compute(x.values, x.base, width, x.step, p);
        let ties = if p.is_infinite() {
            (0..width)
                .filter(|&i| x.read(i).abs() == norm.scale)
                .count() as f64
        } else {
            1.
        };
        Self {
            x,
            width,
            norm,
            p,
            kind,
            ties,
        }
    }

    fn z(&self, i: usize) -> f64 {
        self.norm.divide(self.x.read(i), 0.)
    }

    fn slope(&self, i: usize) -> f64 {
        self.weighted_slope(i, 1.)
    }

    fn weighted_slope(&self, i: usize, g: f64) -> f64 {
        let x = self.x.read(i);
        if self.norm.scale.is_nan() {
            return f64::NAN;
        }
        if x == 0. {
            return 0.;
        }
        let d = self.norm.scale;
        let k = self.norm.factor;
        match self.p {
            0.5 => product([g * x.signum(), d.sqrt(), k.sqrt()], [x.abs().sqrt()]),
            1. => g * x.signum(),
            1.5 => product([g * x.signum(), x.abs().sqrt()], [d.sqrt(), k.sqrt()]),
            3. => product([g, x, x.abs()], [d, k, d, k]),
            4. => product([g, x, x, x], [d, k, d, k, d, k]),
            2. => product([g, x], [self.norm.scale, self.norm.factor]),
            f64::INFINITY => {
                if x.abs() == self.norm.scale {
                    g * x.signum() / self.ties
                } else {
                    0.
                }
            }
            p => {
                // a = sign(x) (|x|/scale)^(p-1) mass^(1/p-1).
                // Taking the root before the power loses tie weights at
                // p >> 1/epsilon. Split powers on extreme exponent ranges.
                let ratio = x.abs() / self.norm.scale;
                let q = ratio.powf(p - 1.);
                let g = g * x.signum();
                if q.is_normal() && self.norm.factor.is_finite() {
                    return product([g, q, self.norm.factor], [self.norm.mass]);
                }
                if !x.is_finite() || !self.norm.scale.is_finite() {
                    return g * q;
                }
                let n = (p - 1.) * 0.125;
                let r = if ratio.is_normal() || p >= 4. {
                    ratio.powf(n)
                } else {
                    x.abs().powf(n) / self.norm.scale.powf(n)
                };
                let f = self.norm.mass.powf(0.125 / p);
                product(
                    [g, r, r, r, r, r, r, r, r, f, f, f, f, f, f, f, f],
                    [self.norm.mass],
                )
            }
        }
    }

    // d times the Hessian-vector product for d. Hold the selected branch
    // fixed at ties and at coordinates with a singular fractional power.
    fn curvature(&self, i: usize, u: f64, au: f64) -> f64 {
        if self.p == 1. || self.p.is_infinite() {
            return 0.;
        }
        let diagonal = if self.p == 2. {
            1.
        } else if self.x.read(i) == 0. {
            0.
        } else if self.p > 2. {
            let ratio = self.x.read(i).abs() / self.norm.scale;
            ratio.powf(self.p - 2.) * self.norm.factor.powi(2) / self.norm.mass
        } else {
            self.z(i).abs().powf(self.p - 2.)
        };
        (self.p - 1.) * (diagonal * u - self.slope(i) * au)
    }

    // When contracting two extreme cotangents, use units of their largest
    // magnitudes and restore both scales only at the final division.
    fn units(&self, v: Lane<'_, T>) -> f64 {
        if T::DTYPE == DType::F32 {
            return 1.;
        }
        let max = (0..self.width).fold(0f64, |m, i| m.max(v.read(i).abs()));
        if max.is_normal() && !(1e-120..=1e120).contains(&max) || max.is_subnormal() {
            max
        } else {
            1.
        }
    }

    fn write(
        &self,
        out: &mut crate::ExactOutput<T>,
        outer: Lane<'_, T>,
        inner: Option<Lane<'_, T>>,
        push: bool,
    ) -> Result<()> {
        let width = self.width;
        let d = self.norm.scale;
        let k = self.norm.factor;
        let eps = match self.kind {
            Function::Norm => 0.,
            Function::Normalize(e) | Function::QuadraticNorm(e) => e,
        };
        if self.p == 0. || d == 0. || d * k < eps {
            if eps > 0. && matches!(self.kind, Function::QuadraticNorm(_)) {
                if push {
                    let dot = (0..width)
                        .map(|i| product([outer.read(i), self.x.read(i)], [eps]))
                        .sum::<f64>();
                    return out.write_next(T::from_f64(dot));
                }
                for i in 0..width {
                    let g = outer.read(i);
                    let v = inner.map_or_else(|| self.x.read(i), |seed| seed.read(0));
                    out.write_next(T::from_f64(product([g, v], [eps])))?;
                }
                return Ok(());
            }
            if eps > 0. && inner.is_none() {
                for i in 0..width {
                    out.write_next(T::from_f64(outer.read(i) / eps))?;
                }
                return Ok(());
            }
            let count = if push && self.kind.reduced() {
                1
            } else {
                width
            };
            return out.extend_repeated(T::zero(), count);
        }

        if self.kind.reduced() && !push && inner.is_none() {
            let g = outer.read(0);
            for i in 0..width {
                let dx = self.weighted_slope(i, g);
                out.write_next(T::from_f64(dx))?;
            }
            return Ok(());
        }

        let us = self.units(outer);
        let u = |i| outer.read(i) / us;
        if inner.is_some() || push {
            let au = (0..width).map(|i| self.slope(i) * u(i)).sum::<f64>();
            if self.kind.reduced() {
                if let Some(g) = inner {
                    for i in 0..width {
                        let h = self.curvature(i, u(i), au);
                        out.write_next(T::from_f64(product([g.read(0), us, h], [d, k])))?;
                    }
                    return Ok(());
                }
                return out.write_next(T::from_f64(au * us));
            }
            if let Some(seed) = inner {
                let gs = self.units(seed);
                let g = |i| seed.read(i) / gs;
                let gz = (0..width).map(|i| g(i) * self.z(i)).sum::<f64>();
                let gu = (0..width).map(|i| g(i) * u(i)).sum::<f64>();
                // Differentiate (g·u - (g·z)(a·u)) / d with respect to x.
                for i in 0..width {
                    let a = self.slope(i);
                    let term =
                        a * (2. * gz * au - gu) - g(i) * au - gz * self.curvature(i, u(i), au);
                    out.write_next(T::from_f64(product([term, us, gs], [d, k, d, k])))?;
                }
            } else {
                for i in 0..width {
                    let term = u(i) - self.z(i) * au;
                    out.write_next(T::from_f64(product([term, us], [d, k])))?;
                }
            }
        } else {
            let uz = (0..width).map(|i| u(i) * self.z(i)).sum::<f64>();
            for i in 0..width {
                let slope = self.slope(i);
                let dx = if slope == 0. && uz.is_finite() {
                    product([outer.read(i)], [d, k])
                } else {
                    product([u(i) - slope * uz, us], [d, k])
                };
                out.write_next(T::from_f64(dx))?;
            }
        }
        Ok(())
    }
}
