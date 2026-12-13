//! First derivatives are ordinary differentiable expressions. Reapplying
//! the transform advances the polygamma order and differentiates products.
use super::{Primitive, nonlinear::Source};
use crate::{DType, Error, Result, Special};
use std::f64::consts::FRAC_2_SQRT_PI;

pub(super) fn slope<V>(
    op: Special,
    dtype: DType,
    mut read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::{Exp, Mul, Neg, Scalar, Sub};
    use Source::{Input, Output};
    use Special::*;
    match op {
        Erf | Erfc | Erfinv => {
            let (v, factor) = match op {
                Erf => (read(Input(0))?, FRAC_2_SQRT_PI),
                Erfc => (read(Input(0))?, -FRAC_2_SQRT_PI),
                _ => (read(Output)?, FRAC_2_SQRT_PI.recip()),
            };
            let square = bind(Mul, &[&v, &v])?;
            let power = if op == Erfinv {
                square
            } else {
                bind(Neg, &[&square])?
            };
            let density = bind(Exp, &[&power])?;
            let scale = bind(Scalar(factor, dtype), &[])?;
            bind(Mul, &[&scale, &density])
        }
        Gamma => {
            let psi = bind(Primitive::Special(Digamma), &[&read(Input(0))?])?;
            bind(Mul, &[&read(Output)?, &psi])
        }
        Lgamma | PositiveLgamma => bind(Primitive::Special(Digamma), &[&read(Input(0))?]),
        Digamma | Polygamma(_) => {
            let n = match op {
                Polygamma(n) => n.checked_add(1).ok_or(Error::InvalidArgument {
                    op: "polygamma",
                    reason: "derivative order exceeds u32",
                })?,
                _ => 1,
            };
            bind(Primitive::Special(Polygamma(n)), &[&read(Input(0))?])
        }
        BesselJn(n) | BesselYn(n) => {
            let next = n.checked_add(1).ok_or(Error::InvalidArgument {
                op: op.name(),
                reason: "Bessel derivative order exceeds u16",
            })?;
            let at = |order| {
                Primitive::Special(if matches!(op, BesselJn(_)) {
                    BesselJn(order)
                } else {
                    BesselYn(order)
                })
            };
            let x = read(Input(0))?;
            let upper = bind(at(next), &[&x])?;
            if n == 0 {
                return bind(Neg, &[&upper]);
            }
            let lower = bind(at(n - 1), &[&x])?;
            let difference = bind(Sub, &[&lower, &upper])?;
            let half = bind(Scalar(0.5, dtype), &[])?;
            bind(Mul, &[&difference, &half])
        }
        Zeta(exponent) => {
            let s = exponent.value();
            let next = bind(
                Primitive::Special(Special::zeta(s + 1.)?),
                &[&read(Input(0))?],
            )?;
            let scale = bind(Scalar(-s, dtype), &[])?;
            bind(Mul, &[&scale, &next])
        }
        Betainc(shape) => bind(Primitive::Special(BetaDensity(shape)), &[&read(Input(0))?]),
        BetaDensity(shape) => {
            let (a, b) = shape.parameters();
            let x = read(Input(0))?;
            if a >= 1. && b >= 1. {
                // d p(a,b) = (a+b-1) [p(a-1,b) - p(a,b-1)]. A term
                // with shape zero vanishes. Unlike a log derivative this
                // stays regular at the endpoints of polynomial densities.
                let mut lowered = |left| match shape.lower(left) {
                    Some(s) => bind(Primitive::Special(BetaDensity(s)), &[&x]),
                    None => bind(Scalar(0., dtype), &[]),
                };
                let left = lowered(true)?;
                let right = lowered(false)?;
                let delta = bind(Sub, &[&left, &right])?;
                let scale = if a == 1. && b == 1. {
                    read(Output)?
                } else {
                    bind(Scalar(a + b - 1., dtype), &[])?
                };
                return bind(Mul, &[&scale, &delta]);
            }
            let one = bind(Scalar(1., dtype), &[])?;
            let y = bind(Sub, &[&one, &x])?;
            let da = bind(Scalar(a - 1., dtype), &[])?;
            let db = bind(Scalar(b - 1., dtype), &[])?;
            let left = if a == 1. {
                da
            } else {
                bind(Primitive::Div, &[&da, &x])?
            };
            let right = if b == 1. {
                db
            } else {
                bind(Primitive::Div, &[&db, &y])?
            };
            let delta = bind(Sub, &[&left, &right])?;
            bind(Mul, &[&delta, &read(Output)?])
        }
        LogNdtr => bind(Primitive::Special(LogNdtrSlope), &[&read(Input(0))?]),
        LogNdtrSlope => {
            let ratio = read(Output)?;
            let total = bind(Primitive::Special(LogNdtrRemainder), &[&read(Input(0))?])?;
            let negative = bind(Neg, &[&ratio])?;
            bind(Mul, &[&negative, &total])
        }
        LogNdtrRemainder => {
            let ratio = bind(Primitive::Special(LogNdtrSlope), &[&read(Input(0))?])?;
            let product = bind(Mul, &[&ratio, &read(Output)?])?;
            let one = bind(Scalar(1., dtype), &[])?;
            bind(Sub, &[&one, &product])
        }
    }
}
