//! Lp norms and vector normalization. In backward, place the vector axis
//! last so a group is read in logical order regardless of its stride.
use super::{Context, arithmetic::product, cast};
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::utils::ReduceElement;
use crate::tensor::ScaledNorm;
use crate::{DType, Error, Layout, Result, Tensor, WithDType};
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

fn cuda_norm_direction(input: &Tensor, seed: &Tensor, p: f64) -> Result<Tensor> {
    if input.elem_count() == 0 {
        return input.zeros_like();
    }
    let x = cast(input, DType::F64)?;
    let d = cast(seed, DType::F64)?;
    let slope = if p == 1. {
        x.detach().sign()?
    } else {
        let norm = x.norm()?;
        let inactive = norm.detach().eq_scalar(0f64)?;
        let safe = inactive.where_cond(&norm.ones_like()?, &norm)?;
        x.broadcast_div(&safe)?
    };
    let value = slope.broadcast_mul(&d)?;
    cast(&value, seed.dtype())
}

impl VectorRule {
    pub(in crate::autograd) fn push(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
        d: &Tensor,
        shape: &crate::Shape,
    ) -> Result<Tensor> {
        let ctx = Context(node, d.requires_grad());
        if d.elem_count() == 0 {
            return Tensor::zeros(shape, d.dtype(), d.device());
        }
        let push = |input: &Tensor, dim: usize, p: f64, kind: Function| {
            let x = input.movedim(dim as isize, -1)?;
            let u = d.movedim(dim as isize, -1)?;
            let value = direction(&x, &u, p, kind)?;
            if kind.reduced() {
                value.reshape(shape)
            } else {
                value.movedim(-1, dim as isize)
            }
        };
        match self {
            Self::Norm { input, dim, p } => {
                let x = ctx.input(input, 0)?;
                if x.device().is_cuda() && dim.is_none() && matches!(*p, 1. | 2.) {
                    return cuda_norm_direction(&x, d, *p)?.sum_all()?.reshape(shape);
                }
                match *dim {
                    Some(axis) => push(&x, axis, *p, Function::Norm),
                    None => direction(&x.flatten_all()?, &d.flatten_all()?, *p, Function::Norm)?
                        .reshape(shape),
                }
            }
            Self::Normalize { input, dim, p, eps } => {
                push(&ctx.input(input, 0)?, *dim, *p, Function::Normalize(*eps))
            }
            Self::Cosine { lhs, rhs, dim, eps } => {
                let (a, b) = if position == 0 {
                    (lhs, rhs)
                } else {
                    (rhs, lhs)
                };
                let x = ctx.input(a, position)?;
                let y = ctx.input(b, 1 - position)?;
                let dx = push(&x, *dim, 2., Function::Normalize(*eps))?;
                dx.mul(&y.normalize(*dim, 2., *eps)?)?
                    .sum(*dim)?
                    .reshape(shape)
            }
            Self::Pullback { input, p, kind, .. } if position == 1 => {
                let x = ctx.input(input, 0)?;
                pullback(&x, x.rank() - 1, *p, *kind, d)
            }
            Self::Pullback { .. } => self.apply(position, d, &ctx),
        }
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Norm { input, dim, p } => {
                let x = ctx.input(input, 0)?;
                if x.device().is_cuda() && dim.is_none() && matches!(*p, 1. | 2.) {
                    return cuda_norm_direction(&x, grad, *p);
                }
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
                if !ctx.recording() {
                    return evaluate(&Tensor::from_saved(input)?, grad, *p, *kind, action);
                }
                let x = cast(&ctx.input(input, 0)?, DType::F64)?;
                let u = cast(grad, DType::F64)?;
                let g = match action {
                    Action::Second(seed) => Some(cast(&ctx.input(seed, 1)?, DType::F64)?),
                    Action::Push => None,
                    Action::Pull => unreachable!(),
                };
                cast(&contraction(&x, &u, g.as_ref(), *p, *kind)?, grad.dtype())
            }
        }
    }
}

fn direction(x: &Tensor, u: &Tensor, p: f64, kind: Function) -> Result<Tensor> {
    if x.requires_grad() || u.requires_grad() {
        return cast(
            &contraction(&cast(x, DType::F64)?, &cast(u, DType::F64)?, None, p, kind)?,
            u.dtype(),
        );
    }
    evaluate(x, u, p, kind, Action::Push)
}

// Differentiate J(x)^T g in the seed (J u) or in the input (H_g u).
// Keep x, g and u separate so another transform can select any of them.
// All vectors have their feature axis last, including for noncontiguous views.
fn contraction(
    x: &Tensor,
    u: &Tensor,
    g: Option<&Tensor>,
    p: f64,
    kind: Function,
) -> Result<Tensor> {
    let axis = x.rank() - 1;
    let eps = match kind {
        Function::Norm if p == 0. => {
            return if g.is_some() {
                x.zeros_like()
            } else {
                Tensor::zeros(&x.dims()[..axis], x.dtype(), x.device())
            };
        }
        Function::Norm => 0.,
        Function::QuadraticNorm(eps) => {
            // The gradient of the continued L2 norm is normalize(x). Its
            // Jacobian is symmetric, including inside the epsilon ball.
            return match g {
                Some(g) => pullback(x, axis, p, Function::Normalize(eps), u)?
                    .broadcast_mul(&g.unsqueeze(axis)?),
                None => x.normalize(axis, p, eps)?.mul(u)?.sum(axis),
            };
        }
        Function::Normalize(eps) => eps,
    };
    // A fixed change of units cancels in d = scale * ||x/scale||. Keep
    // the factors separate so d can exceed the largest finite value.
    let scale = x.detach().abs()?.max_keepdim(axis)?.clamp_min(1f64)?;
    let norm = x.broadcast_div(&scale)?.vector_norm(axis, p, true)?;
    let inactive = if eps == 0. {
        norm.eq_scalar(0f64)?
    } else {
        norm.mul(&scale)?.lt_scalar(eps)?
    };
    let fallback = if eps == 0. {
        norm.ones_like()?
    } else {
        scale.rdiv_scalar(eps)?
    };
    let factor = inactive.where_cond(&fallback, &norm)?;
    let divide = |v: &Tensor| v.broadcast_div(&scale)?.broadcast_div(&factor);
    let zero = x.zeros_like()?;
    let z = x.normalize(axis, p, eps)?;
    let slope = if p == 2. {
        z.clone()
    } else {
        // Reuse the scaled slope kernel, including the selected weights
        // at infinity-norm ties and zero coordinates of fractional norms.
        pullback(
            x,
            axis,
            p,
            Function::Norm,
            &norm.squeeze(axis)?.ones_like()?,
        )?
    };
    let a = inactive.where_cond(&zero, &slope)?;
    let au = a.mul(u)?.sum_keepdim(axis)?;
    let Some(g) = g else {
        if kind.reduced() {
            return au.squeeze(axis);
        }
        let push = divide(&u.sub(&z.broadcast_mul(&au)?)?)?;
        return if eps == 0. {
            inactive.where_cond(&zero, &push)
        } else {
            Ok(push)
        };
    };

    // d H_d u = (p-1) (|z|^(p-2) u - a (a.u)). Even powers
    // retain higher derivatives at a zero coordinate of a nonzero row.
    let curvature = if p == 1. || p.is_infinite() {
        zero.clone()
    } else {
        let diagonal_u = if p == 2. {
            u.clone()
        } else {
            // a/z preserves tie weights even when |z| rounds to one at
            // large p. Only the polynomial branch extends through zero.
            let singular = z.eq_scalar(0f64)?;
            let safe = singular.where_cond(&z.ones_like()?, &z)?;
            let at_zero = if p % 2. == 0. {
                z.powf(p - 2.)?
            } else {
                zero.clone()
            };
            singular.where_cond(&at_zero, &a.div(&safe)?)?.mul(u)?
        };
        let h = diagonal_u.sub(&a.broadcast_mul(&au)?)?.affine(p - 1., 0.)?;
        inactive.where_cond(&zero, &h)?
    };
    if kind.reduced() {
        return divide(&curvature.broadcast_mul(&g.unsqueeze(axis)?)?);
    }
    let gz = g.mul(&z)?.sum_keepdim(axis)?;
    let gu = g.mul(u)?.sum_keepdim(axis)?;
    let weight = gz.mul(&au)?.affine(2., 0.)?.sub(&gu)?;
    let term = a
        .broadcast_mul(&weight)?
        .sub(&g.broadcast_mul(&au)?)?
        .sub(&curvature.broadcast_mul(&gz)?)?;
    divide(&divide(&term)?)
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
        let data = seed.storage.as_ref().cpu()?;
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
