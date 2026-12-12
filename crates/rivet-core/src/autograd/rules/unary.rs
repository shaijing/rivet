//! Local first and second derivatives. First-order reverse multiplies the
//! seed directly into the result. Nested reverse records the slope as a
//! function of the projected input so both factors remain differentiable.
use super::Context;
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::{math::FloatElement, numerics::Unary};
use crate::{DType, Error, Result, Tensor, WithDType};
use std::{f64::consts, sync::Arc};

#[derive(Debug, Clone, Copy)]
pub(crate) enum LocalOp {
    Abs,
    Elu(f64),
    Power(f64),
    Log1p,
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
    second: bool,
}

impl Tensor {
    #[inline]
    pub(crate) fn record_unary(self, x: &Self, op: LocalOp, name: &'static str) -> Result<Self> {
        self.record([x], || {
            Ok(VjpRule::Unary(UnaryRule {
                op,
                input: x.save_value(name)?,
                second: false,
            }))
        })
    }
}

impl UnaryRule {
    pub(super) fn apply(&self, grad: &Tensor, ctx: &Context<'_>) -> Result<Tensor> {
        let x = ctx.input(&self.input, 0)?;
        if !x.requires_grad() {
            return self.map(&x, Some(grad));
        }
        let slope = self.map(&x, None)?.record([&x], || {
            Ok(VjpRule::Unary(Self {
                second: true,
                ..self.clone()
            }))
        })?;
        grad.mul(&slope)
    }

    fn map(&self, x: &Tensor, seed: Option<&Tensor>) -> Result<Tensor> {
        match x.dtype() {
            DType::F32 => self.typed::<f32>(x, seed),
            DType::F64 => self.typed::<f64>(x, seed),
            dtype => Err(Error::UnsupportedDTypeForOp {
                op: "unary_backward",
                dtype,
            }),
        }
    }

    fn typed<T: WithDType + FloatElement>(
        &self,
        x: &Tensor,
        seed: Option<&Tensor>,
    ) -> Result<Tensor> {
        x.with_cpu_storage_inner(|storage, layout| {
            let values = T::cpu_storage_ref_as_slice(storage)?;
            let slopes = layout.strided_index().map(|i| {
                let (first, second) = self.op.derivatives(values[i].to_f64());
                if self.second { second } else { first }
            });
            match seed {
                None => Tensor::from_exact_iter(slopes.map(T::from_f64), x.shape(), x.device()),
                Some(g) => g.with_cpu_storage_inner(|storage, layout| {
                    let seeds = T::cpu_storage_ref_as_slice(storage)?;
                    let result = slopes
                        .zip(layout.strided_index())
                        .map(|(d, i)| T::from_f64(d * seeds[i].to_f64()));
                    Tensor::from_exact_iter(result, x.shape(), x.device())
                }),
            }
        })
    }
}

impl LocalOp {
    fn derivatives(self, x: f64) -> (f64, f64) {
        match self {
            Self::Abs => (if x == 0. { 0. } else { x.signum() }, 0.),
            Self::Elu(alpha) => {
                if x > 0. {
                    (1., 0.)
                } else {
                    let v = alpha * x.exp();
                    (v, v)
                }
            }
            Self::Power(n) => match n {
                0. => (0., 0.),
                1. => (1., 0.),
                _ => (n * x.powf(n - 1.), n * (n - 1.) * x.powf(n - 2.)),
            },
            Self::Log1p => {
                let v = (1. + x).recip();
                (v, -v * v)
            }
            Self::Expm1 => (x.exp(), x.exp()),
            Self::Sqrt => {
                let v = 0.5 / x.sqrt();
                (v, -0.5 * v / x)
            }
            Self::Reciprocal => {
                let v = x.recip();
                (-v * v, 2. * v * v * v)
            }
            Self::Rsqrt => {
                let v = 1. / x.sqrt();
                (-0.5 * v / x, 0.75 * v / x / x)
            }
            Self::Numeric(op) => numeric(op, x),
        }
    }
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
            let d = 1. - t * t;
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
        Erf => {
            let d = consts::FRAC_2_SQRT_PI * (-x * x).exp();
            (d, -2. * x * d)
        }
        Deg2Rad => (consts::PI / 180., 0.),
        Rad2Deg => (180. / consts::PI, 0.),
        LeakyRelu(slope) => (if x > 0. { 1. } else { slope }, 0.),
        Softplus | Sigmoid | Silu => {
            let s = crate::cpu_backend::numerics::sigmoid(x);
            let d = s * (1. - s);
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
