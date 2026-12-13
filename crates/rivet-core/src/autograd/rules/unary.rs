//! Local derivatives. First-order reverse multiplies the
//! seed directly into the result. Nested reverse records the same product
//! with edges for both the projected input and the upstream cotangent.
use super::{Context, arithmetic::product, cast};
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::{math::FloatElement, numerics::Unary};
use crate::{CpuStorageRef, DType, Error, Result, Tensor, WithDType};
use std::{f64::consts, sync::Arc};

#[derive(Debug, Clone, Copy)]
pub(crate) enum LocalOp {
    Abs,
    Elu(f64),
    Power(f64),
    Log1p,
    Exp,
    Expm1,
    Sqrt,
    Reciprocal,
    Rsqrt,
    Numeric(Unary),
}

#[derive(Debug, Clone)]
pub(crate) struct UnaryRule {
    op: LocalOp,
    input: Arc<SavedTensor>,
    seed: Option<Arc<SavedTensor>>,
}

impl Tensor {
    #[inline]
    pub(crate) fn record_unary(self, x: &Self, op: LocalOp, name: &'static str) -> Result<Self> {
        self.record([x], || {
            Ok(VjpRule::Unary(UnaryRule {
                op,
                input: x.save_value(name)?,
                seed: None,
            }))
        })
    }
}

impl UnaryRule {
    /// The seed-weighted backward operation has its own derivative.
    pub(in crate::autograd) fn forward(&self) -> Option<(LocalOp, &Arc<SavedTensor>)> {
        self.seed.is_none().then_some((self.op, &self.input))
    }

    // The normal output is an accurate slope. If exp has rounded to zero,
    // a subnormal or infinity, keep x instead to rescale before rounding.
    pub(crate) fn exp(x: &Tensor, output: &Tensor) -> Result<VjpRule> {
        // A nested reverse also needs to combine two cotangents before
        // rounding, even when the forward exponential is normal.
        let nested = x
            .history()
            .is_some_and(|node| !node.layer.parent.is_eager());
        let normal = output.device().is_cpu()
            && !nested
            && output.with_cpu_storage_inner(|storage, _| {
                Ok(match storage {
                    CpuStorageRef::F32(v) => v.iter().fold(true, |ok, x| ok & x.is_normal()),
                    CpuStorageRef::F64(v) => v.iter().fold(true, |ok, x| ok & x.is_normal()),
                    _ => false,
                })
            })?;
        if normal {
            Ok(VjpRule::Activation(super::ActivationRule::Exp(
                output.save_value("exp")?,
            )))
        } else {
            Ok(VjpRule::Unary(Self {
                op: LocalOp::Exp,
                input: x.save_value("exp")?,
                seed: None,
            }))
        }
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        if grad.device().is_cuda() && !matches!(self.op, LocalOp::Numeric(Unary::Special(_))) {
            let x = ctx.input(&self.input, 0)?;
            return self.op.cuda_product(&x, grad);
        }
        if let LocalOp::Numeric(Unary::Special(op)) = self.op {
            use crate::autograd::ir::linear::nonlinear::{Source, coefficient};
            use crate::autograd::{Primitive, TensorSpec};
            let x = cast(&ctx.input(&self.input, 0)?, DType::F64)?;
            let slope = coefficient(
                &Primitive::Special(op),
                0,
                &TensorSpec::of(&x),
                |source| match source {
                    Source::Input(_) => Ok(x.clone()),
                    Source::Output => x.special(op),
                },
                |p, args| {
                    let result = p.execute(args)?;
                    if args.is_empty() && grad.device().is_cuda() {
                        result.to_device(grad.device())
                    } else {
                        Ok(result)
                    }
                },
            )?;
            return cast(&slope.mul(&cast(grad, DType::F64)?)?, grad.dtype());
        }
        if let LocalOp::Power(n) = self.op {
            return super::arithmetic::scalar_power_backward(&self.input, n, grad, ctx);
        }
        let outer = ctx
            .recording()
            .then(|| ctx.input(&self.input, 0))
            .transpose()?;
        // A seed-only VJP can reuse a bounded trigonometric slope for
        // the outer pass instead of evaluating the same function twice.
        // F32 must round once after weighting, as in the joint VJP.
        if grad.dtype() == DType::F64
            && (position == 1 || self.seed.is_none())
            && let Some(x) = &outer
            && !x.requires_grad()
            && grad.requires_grad()
        {
            match self.op {
                LocalOp::Numeric(Unary::Sin) => return grad.mul(&x.cos()?),
                LocalOp::Numeric(Unary::Cos) => return grad.mul(&x.sin()?.neg()?),
                _ => {}
            }
        }
        // d(g f'(x))/dx = g f''(x), d(g f'(x))/dg = f'(x).
        let seed = if position == 0 {
            self.seed.as_deref()
        } else {
            None
        };
        // A second partial that is itself being differentiated has three
        // operands. Replacing the saved seed here would silently lose the
        // earlier cotangent. Express the curvature in ordinary primitives
        // so every further pass uses the same rules, including for seeds.
        if let (Some(x), Some(inner)) = (&outer, seed) {
            let x = cast(x, DType::F64)?;
            let g = cast(&ctx.input(inner, 1)?, DType::F64)?;
            let h = cast(grad, DType::F64)?;
            let result = self.op.curvature(&x)?.mul(&g.mul(&h)?)?;
            return cast(&result, grad.dtype());
        }
        let product = match grad.dtype() {
            DType::F32 => self.typed::<f32>(grad, seed)?,
            DType::F64 => self.typed::<f64>(grad, seed)?,
            dtype => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "unary_backward",
                    dtype,
                });
            }
        };
        let Some(x) = outer else {
            return Ok(product);
        };
        // Keep the multiplication differentiable even for a constant x.
        // Saving g is only necessary when propagating into x. A separately
        // materialized f'(x) could overflow or underflow before multiplying.
        product.record([&x, grad], || {
            Ok(VjpRule::Unary(Self {
                seed: x
                    .requires_grad()
                    .then(|| grad.save_value("unary_backward"))
                    .transpose()?,
                ..self.clone()
            }))
        })
    }

    fn typed<T: WithDType + FloatElement>(
        &self,
        grad: &Tensor,
        seed: Option<&SavedTensor>,
    ) -> Result<Tensor> {
        let input = self.input.storage.as_ref().cpu()?;
        let values = T::cpu_storage_as_slice(input)?;
        grad.with_cpu_storage_inner(|storage, layout| {
            let cotangent = T::cpu_storage_ref_as_slice(storage)?;
            // Contiguous views can start at a non-zero offset. Iterating
            // slices avoids per-element stride updates for all three inputs.
            if let Some((a, b)) = self.input.layout.contiguous_offsets()
                && let Some((c, d)) = layout.contiguous_offsets()
            {
                let pairs = values[a..b].iter().zip(&cotangent[c..d]);
                if let Some(seed) = seed {
                    if let Some((e, f)) = seed.layout.contiguous_offsets() {
                        let data = seed.storage.as_ref().cpu()?;
                        let seeds = T::cpu_storage_as_slice(data)?;
                        let iter = pairs.zip(&seeds[e..f]).map(|((x, g), s)| {
                            T::from_f64(self.op.product::<T>(
                                x.to_f64(),
                                g.to_f64(),
                                Some(s.to_f64()),
                            ))
                        });
                        return Tensor::from_exact_iter(iter, grad.shape(), grad.device());
                    }
                } else {
                    let iter = pairs.map(|(x, g)| {
                        T::from_f64(self.op.product::<T>(x.to_f64(), g.to_f64(), None))
                    });
                    return Tensor::from_exact_iter(iter, grad.shape(), grad.device());
                }
            }
            let pairs = self
                .input
                .layout
                .strided_index()
                .zip(layout.strided_index())
                .map(|(i, j)| (values[i].to_f64(), cotangent[j].to_f64()));
            if let Some(seed) = seed {
                let data = seed.storage.as_ref().cpu()?;
                let seeds = T::cpu_storage_as_slice(data)?;
                let iter = pairs.zip(seed.layout.strided_index()).map(|((x, g), k)| {
                    T::from_f64(self.op.product::<T>(x, g, Some(seeds[k].to_f64())))
                });
                Tensor::from_exact_iter(iter, grad.shape(), grad.device())
            } else {
                let iter = pairs.map(|(x, g)| T::from_f64(self.op.product::<T>(x, g, None)));
                Tensor::from_exact_iter(iter, grad.shape(), grad.device())
            }
        })
    }
}

// A finite exp can round to zero or infinity before either cotangent
// is included. Eight factors cover all products recoverable by two seeds.
pub(super) fn scaled_exp(x: f64, g: f64, h: f64) -> f64 {
    if !x.is_finite() || !g.is_finite() || !h.is_finite() || x.abs() < 700. {
        return product([x.exp(), g, h], []);
    }
    if g == 0. || h == 0. {
        return g * h;
    }
    let r = (x * 0.125).exp();
    product([r, r, r, r, r, r, r, r, g, h], [])
}

impl LocalOp {
    // The product stays in ordinary tensor operations so an outer transform
    // can trace both the primal and the seed on the originating stream.
    pub(in crate::autograd) fn cuda_product(self, input: &Tensor, seed: &Tensor) -> Result<Tensor> {
        let x = cast(input, DType::F64)?;
        let g = cast(seed, DType::F64)?;
        let result = match self {
            Self::Abs => g.mul(&x.detach().sign()?)?,
            Self::Log1p => g.div(&x.add_scalar(1f64)?)?,
            Self::Exp | Self::Expm1 => {
                // Keep a representable weighted exponential even when exp(x)
                // alone overflows f64, or underflows before weighting.
                let factor = x.mul_scalar(0.25f64)?.exp()?;
                g.mul(&factor)?.mul(&factor)?.mul(&factor)?.mul(&factor)?
            }
            Self::Sqrt => g.div(&x.sqrt()?)?.mul_scalar(0.5f64)?,
            Self::Reciprocal => g.neg()?.div(&x)?.div(&x)?,
            Self::Rsqrt => g.div(&x.sqrt()?)?.div(&x)?.mul_scalar(-0.5f64)?,
            Self::Numeric(op) => {
                use Unary::*;
                let slope = match op {
                    Sin => x.cos()?,
                    Cos => x.sin()?.neg()?,
                    Tan => x.tan()?.square()?.add_scalar(1f64)?,
                    Asin | Acos => {
                        let d = x.square()?.affine(-1., 1.)?.rsqrt()?;
                        if matches!(op, Acos) { d.neg()? } else { d }
                    }
                    Atan => x.square()?.add_scalar(1f64)?.recip()?,
                    Sinh => x.cosh()?,
                    Cosh => x.sinh()?,
                    Tanh => {
                        let v = x.mul_scalar(2f64)?;
                        v.sigmoid()?.mul(&v.neg()?.sigmoid()?)?.mul_scalar(4f64)?
                    }
                    Asinh => x.square()?.add_scalar(1f64)?.rsqrt()?,
                    Acosh => x
                        .sub_scalar(1f64)?
                        .sqrt()?
                        .recip()?
                        .div(&x.add_scalar(1f64)?.sqrt()?)?,
                    Atanh => x.square()?.affine(-1., 1.)?.recip()?,
                    Deg2Rad => {
                        return cast(&g.mul_scalar(std::f64::consts::PI / 180.)?, seed.dtype());
                    }
                    Rad2Deg => {
                        return cast(&g.mul_scalar(180. / std::f64::consts::PI)?, seed.dtype());
                    }
                    LeakyRelu(alpha) => x
                        .gt_scalar(0f64)?
                        .where_cond(&x.ones_like()?, &Tensor::full(alpha, (), x.device())?)?,
                    Softplus => x.sigmoid()?,
                    Sigmoid | Silu => {
                        let s = x.sigmoid()?;
                        let d = s.mul(&x.neg()?.sigmoid()?)?;
                        if matches!(op, Sigmoid) {
                            d
                        } else {
                            let zero = x.zeros_like()?;
                            let active = d.ne_scalar(0f64)?;
                            s.add(&active.where_cond(&x, &zero)?.mul(&d)?)?
                        }
                    }
                    Special(crate::Special::Erf | crate::Special::Erfc) => {
                        let factor = if matches!(op, Special(crate::Special::Erf)) {
                            consts::FRAC_2_SQRT_PI
                        } else {
                            -consts::FRAC_2_SQRT_PI
                        };
                        x.square()?.neg()?.exp()?.mul_scalar(factor)?
                    }
                    Special(crate::Special::Erfinv) => x
                        .erfinv()?
                        .square()?
                        .exp()?
                        .mul_scalar(0.5 * consts::PI.sqrt())?,
                    GeluErf => {
                        let cdf = x
                            .mul_scalar(-consts::FRAC_1_SQRT_2)?
                            .erfc()?
                            .mul_scalar(0.5f64)?;
                        let pdf = x
                            .square()?
                            .mul_scalar(-0.5f64)?
                            .exp()?
                            .div_scalar((2. * consts::PI).sqrt())?;
                        let active = pdf.detach().ne_scalar(0f64)?;
                        cdf.add(&active.where_cond(&x, &x.zeros_like()?)?.mul(&pdf)?)?
                    }
                    Gelu => {
                        let c = consts::FRAC_2_PI.sqrt();
                        let xx = x.square()?;
                        let t = x.mul(&xx.affine(0.044715, 1.)?)?.mul_scalar(c)?.tanh()?;
                        let dt = t
                            .square()?
                            .affine(-1., 1.)?
                            .mul(&xx.affine(3. * 0.044715 * c, c)?)?;
                        let slope = t.add_scalar(1f64)?;
                        let correction = t
                            .detach()
                            .abs()?
                            .eq_scalar(1f64)?
                            .where_cond(&x.zeros_like()?, &x.mul(&dt)?)?;
                        slope.add(&correction)?.mul_scalar(0.5f64)?
                    }
                    _ => {
                        return Err(Error::UnsupportedBackendOperation {
                            op: "cuda_unary_backward",
                        });
                    }
                };
                g.mul(&slope)?
            }
            Self::Elu(alpha) => {
                let positive = x.detach().gt_scalar(0f64)?;
                let negative = positive.where_cond(&x.zeros_like()?, &x)?;
                positive.where_cond(&g, &g.mul(&negative.exp()?)?.mul_scalar(alpha)?)?
            }
            Self::Power(0.) => g.zeros_like()?,
            Self::Power(1.) => g,
            Self::Power(n) => g.mul(&x.powf(n - 1.)?)?.mul_scalar(n)?,
        };
        cast(&result, seed.dtype())
    }

    // The terminal pass uses product() below to avoid materializing
    // potentially unrepresentable slopes. Here the expression must keep
    // its graph. Use the same F64 intermediate precision for F32 inputs.
    fn curvature(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Exp | Self::Expm1 => x.exp(),
            Self::Reciprocal => x.powf(-3.)?.affine(2., 0.),
            Self::Rsqrt => x.powf(-2.5)?.affine(0.75, 0.),
            Self::Sqrt => x.powf(-1.5)?.affine(-0.25, 0.),
            Self::Log1p => x.affine(1., 1.)?.powf(-2.)?.neg(),
            Self::Power(_) => unreachable!("power uses the shared arithmetic rule"),
            Self::Abs => x.zeros_like(),
            Self::Elu(alpha) => {
                let active = x.gt_scalar(0f64)?;
                let zero = x.zeros_like()?;
                let negative = active.where_cond(&zero, x)?;
                active.where_cond(&zero, &negative.exp()?.affine(alpha, 0.)?)
            }
            Self::Numeric(op) => numeric_curvature(op, x),
        }
    }

    fn product<T: WithDType>(self, x: f64, g: f64, seed: Option<f64>) -> f64 {
        let h = seed.unwrap_or(1.);
        match (self, seed.is_some()) {
            (Self::Exp | Self::Expm1, _) => scaled_exp(x, g, h),
            (Self::Reciprocal, false) => product([-g, h], [x, x]),
            (Self::Reciprocal, true) => product([2., g, h], [x, x, x]),
            (Self::Rsqrt, false) => product([-0.5, g, h], [x, x.sqrt()]),
            (Self::Rsqrt, true) => product([0.75, g, h], [x, x, x.sqrt()]),
            (Self::Sqrt, false) => product([0.5, g], [x.sqrt()]),
            (Self::Sqrt, true) => product([-0.25, g, h], [x, x.sqrt()]),
            (Self::Log1p, false) => product([g], [1. + x]),
            (Self::Log1p, true) => product([-g, h], [1. + x, 1. + x]),
            (Self::Power(_), _) => unreachable!("power uses the shared arithmetic rule"),
            (Self::Abs, true) => 0. * g * h,
            (Self::Abs, false) => g * if x == 0. { 0. } else { x.signum() },
            (Self::Elu(alpha), second) => {
                if x > 0. {
                    if second { 0. * g * h } else { g }
                } else {
                    product([alpha, x.exp(), g, h], [])
                }
            }
            (Self::Numeric(op), _) => {
                let (first, curvature) = numeric(op, x);
                match seed {
                    // Two nonzero F32 cotangents always multiply to a
                    // normal F64, including the smallest subnormals.
                    Some(s) if T::DTYPE == DType::F32 => curvature * (s * g),
                    Some(s) => product([curvature, s, g], []),
                    None => first * g,
                }
            }
        }
    }
}

fn numeric_curvature(op: Unary, x: &Tensor) -> Result<Tensor> {
    use Unary::*;
    match op {
        Sin => x.sin()?.neg(),
        Cos => x.cos()?.neg(),
        Tan => {
            let t = x.tan()?;
            t.affine(2., 0.)?.mul(&t.square()?.affine(1., 1.)?)
        }
        Asin | Acos => {
            let d = x.square()?.affine(-1., 1.)?.powf(-1.5)?;
            if matches!(op, Asin) {
                x.mul(&d)
            } else {
                x.neg()?.mul(&d)
            }
        }
        Atan => x
            .affine(-2., 0.)?
            .mul(&x.square()?.affine(1., 1.)?.powf(-2.)?),
        Sinh => x.sinh(),
        Cosh => x.cosh(),
        Tanh => {
            let z = x.affine(2., 0.)?;
            let slope = z.sigmoid()?.mul(&z.neg()?.sigmoid()?)?;
            x.tanh()?.affine(-8., 0.)?.mul(&slope)
        }
        Asinh | Acosh => {
            let denominator = if matches!(op, Asinh) {
                x.square()?.affine(1., 1.)?
            } else {
                x.affine(1., -1.)?.mul(&x.affine(1., 1.)?)?
            };
            x.neg()?.mul(&denominator.powf(-1.5)?)
        }
        Atanh => x
            .affine(2., 0.)?
            .mul(&x.square()?.affine(-1., 1.)?.powf(-2.)?),
        Special(_) => unreachable!("special functions use differentiable coefficients"),
        Deg2Rad | Rad2Deg | LeakyRelu(_) => x.zeros_like(),
        Softplus | Sigmoid | Silu => {
            let s = x.sigmoid()?;
            let d = s.mul(&x.neg()?.sigmoid()?)?;
            match op {
                Softplus => Ok(d),
                Sigmoid => d.mul(&s.affine(-2., 1.)?),
                _ => d.mul(&x.mul(&s.affine(-2., 1.)?)?.affine(1., 2.)?),
            }
        }
        GeluErf => {
            let xx = x.square()?;
            let pdf = xx
                .affine(-0.5, 0.)?
                .exp()?
                .affine((2. * consts::PI).sqrt().recip(), 0.)?;
            xx.affine(-1., 2.)?.mul(&pdf)
        }
        Gelu => {
            let c = consts::FRAC_2_PI.sqrt();
            let a = 0.044715;
            let xx = x.square()?;
            let t = x.mul(&xx.affine(c * a, c)?)?.tanh()?;
            let u = xx.affine(3. * a * c, c)?;
            let slope = t.square()?.affine(-1., 1.)?;
            let acceleration = x
                .affine(6. * a * c, 0.)?
                .sub(&t.affine(2., 0.)?.mul(&u.square()?)?)?;
            slope.mul(&u.add(&x.affine(0.5, 0.)?.mul(&acceleration)?)?)
        }
        Relu | BitwiseNot => unreachable!("ReLU uses a mask and bitwise operations are discrete"),
    }
}

// The primal can round to 1 while the tail of its slope is still
// representable. Use the same symmetric product as the staged rule,
// sharing the exponential between the two sigmoid factors.
fn sigmoid_pair(x: f64) -> (f64, f64) {
    let tail = (-x.abs()).exp();
    let denominator = 1. + tail;
    let large = denominator.recip();
    let small = tail / denominator;
    (if x >= 0. { large } else { small }, large * small)
}

fn numeric(op: Unary, x: f64) -> (f64, f64) {
    use Unary::*;
    match op {
        Sin => (x.cos(), -x.sin()),
        Cos => (-x.sin(), -x.cos()),
        Tan => {
            let t = x.tan();
            let d = 1. + t * t;
            (d, 2. * t * d)
        }
        Asin | Acos => {
            let sign = if matches!(op, Asin) { 1. } else { -1. };
            let d = sign / (1. - x * x).sqrt();
            (d, x * d * d * d)
        }
        Atan => {
            let d = (1. + x * x).recip();
            (d, -2. * x * d * d)
        }
        Sinh => (x.cosh(), x.sinh()),
        Cosh => (x.sinh(), x.cosh()),
        Tanh => {
            let t = x.tanh();
            let d = 4. * sigmoid_pair(2. * x).1;
            (d, -2. * t * d)
        }
        Asinh | Acosh => {
            let d = if matches!(op, Asinh) {
                1. / x.hypot(1.)
            } else {
                1. / (x - 1.).sqrt() / (x + 1.).sqrt()
            };
            (d, -x * d * d * d)
        }
        Atanh => {
            let d = (1. - x * x).recip();
            (d, 2. * x * d * d)
        }
        Special(_) => unreachable!("special functions use differentiable coefficients"),
        Deg2Rad => (consts::PI / 180., 0.),
        Rad2Deg => (180. / consts::PI, 0.),
        LeakyRelu(slope) => (if x > 0. { 1. } else { slope }, 0.),
        Softplus | Sigmoid | Silu => {
            let (s, d) = sigmoid_pair(x);
            match op {
                Softplus => (s, d),
                Sigmoid => (d, d * (1. - 2. * s)),
                _ if d == 0. => (s, 0.),
                _ => (s + x * d, d * (2. + x * (1. - 2. * s))),
            }
        }
        GeluErf => {
            let pdf = (-0.5 * x * x).exp() / (2. * consts::PI).sqrt();
            let cdf = 0.5 * libm::erfc(-x * consts::FRAC_1_SQRT_2);
            if pdf == 0. {
                return (cdf, 0.);
            }
            (cdf + x * pdf, (2. - x * x) * pdf)
        }
        Gelu => {
            let c = consts::FRAC_2_PI.sqrt();
            let a = 0.044715;
            let t = (c * x * (1. + a * x * x)).tanh();
            if t.abs() == 1. {
                return (0.5 * (1. + t), 0.);
            }
            let u = c * (1. + 3. * a * x * x);
            let dt = (1. - t * t) * u;
            let ddt = (1. - t * t) * (6. * a * c * x - 2. * t * u * u);
            (0.5 * (1. + t + x * dt), dt + 0.5 * x * ddt)
        }
        Relu | BitwiseNot => unreachable!("ReLU uses a mask and bitwise operations are discrete"),
    }
}

impl UnaryRule {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        use LocalOp::*;
        let name = match self.op {
            Abs => "abs",
            Elu(_) => "elu",
            Power(_) => "powf",
            Log1p => "log1p",
            Exp => "exp",
            Expm1 => "expm1",
            Sqrt => "sqrt",
            Reciprocal => "recip",
            Rsqrt => "rsqrt",
            Numeric(op) => match op {
                Unary::Sigmoid => "sigmoid",
                Unary::Sin => "sin",
                Unary::Cos => "cos",
                Unary::Tan => "tan",
                Unary::Asin => "asin",
                Unary::Acos => "acos",
                Unary::Atan => "atan",
                Unary::Sinh => "sinh",
                Unary::Cosh => "cosh",
                Unary::Tanh => "tanh",
                Unary::Asinh => "asinh",
                Unary::Acosh => "acosh",
                Unary::Atanh => "atanh",
                Unary::Special(function) => function.name(),
                Unary::Deg2Rad => "deg2rad",
                Unary::Rad2Deg => "rad2deg",
                Unary::Relu => "relu",
                Unary::Silu => "silu",
                Unary::Gelu => "gelu",
                Unary::GeluErf => "gelu_erf",
                Unary::LeakyRelu(_) => "leaky_relu",
                Unary::Softplus => "softplus",
                Unary::BitwiseNot => "bitwise_not",
            },
        };
        (name, saved_bytes([Some(&self.input), self.seed.as_deref()]))
    }
}
