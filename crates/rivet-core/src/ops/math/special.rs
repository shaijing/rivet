//! First derivatives are ordinary differentiable expressions. Reapplying
//! the transform advances the polygamma order and differentiates products.
use crate::ir::Primitive;
use crate::ops::definitions::*;
use crate::{DType, Error, Result, Special};
use std::f64::consts::FRAC_2_SQRT_PI;

pub(crate) struct Rule;

impl PrimitiveRule for Rule {
    const DEF: PrimitiveDef = PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Chain);
}

impl DiagonalRule for Rule {
    fn coefficient<T: Trace>(
        trace: &mut T,
        Operand { op, input, .. }: Operand<'_>,
    ) -> Result<T::Value> {
        use Primitive::*;
        let Special(function) = op else {
            unreachable!("registered primitive family")
        };
        slope(*function, input.dtype, trace)
    }
}

fn slope<T: Trace>(op: Special, dtype: DType, trace: &mut T) -> Result<T::Value> {
    use Primitive::{Exp, Mul, Neg, Scalar, Sub};
    use Source::{Input, Output};
    use Special::*;
    match op {
        Erf | Erfc | Erfinv => {
            let (v, factor) = match op {
                Erf => (trace.read(Input(0))?, FRAC_2_SQRT_PI),
                Erfc => (trace.read(Input(0))?, -FRAC_2_SQRT_PI),
                _ => (trace.read(Output)?, FRAC_2_SQRT_PI.recip()),
            };
            let square = trace.bind(Mul, &[&v, &v])?;
            let power = if op == Erfinv {
                square
            } else {
                trace.bind(Neg, &[&square])?
            };
            let density = trace.bind(Exp, &[&power])?;
            let scale = trace.bind(Scalar(factor, dtype), &[])?;
            trace.bind(Mul, &[&scale, &density])
        }
        Gamma => {
            let psi = trace.bind(Primitive::Special(Digamma), &[&trace.read(Input(0))?])?;
            trace.bind(Mul, &[&trace.read(Output)?, &psi])
        }
        Lgamma | PositiveLgamma => {
            trace.bind(Primitive::Special(Digamma), &[&trace.read(Input(0))?])
        }
        Digamma | Polygamma(_) => {
            let n = match op {
                Polygamma(n) => n.checked_add(1).ok_or(Error::InvalidArgument {
                    op: "polygamma",
                    reason: "derivative order exceeds u32",
                })?,
                _ => 1,
            };
            trace.bind(Primitive::Special(Polygamma(n)), &[&trace.read(Input(0))?])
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
            let x = trace.read(Input(0))?;
            let upper = trace.bind(at(next), &[&x])?;
            if n == 0 {
                return trace.bind(Neg, &[&upper]);
            }
            let lower = trace.bind(at(n - 1), &[&x])?;
            let difference = trace.bind(Sub, &[&lower, &upper])?;
            let half = trace.bind(Scalar(0.5, dtype), &[])?;
            trace.bind(Mul, &[&difference, &half])
        }
        Zeta(exponent) => {
            let s = exponent.value();
            let next = trace.bind(
                Primitive::Special(Special::zeta(s + 1.)?),
                &[&trace.read(Input(0))?],
            )?;
            let scale = trace.bind(Scalar(-s, dtype), &[])?;
            trace.bind(Mul, &[&scale, &next])
        }
        Betainc(shape) => trace.bind(
            Primitive::Special(BetaDensity(shape)),
            &[&trace.read(Input(0))?],
        ),
        BetaDensity(shape) => {
            let (a, b) = shape.parameters();
            let x = trace.read(Input(0))?;
            if a >= 1. && b >= 1. {
                // d p(a,b) = (a+b-1) [p(a-1,b) - p(a,b-1)]. A term
                // with shape zero vanishes. Unlike a log derivative this
                // stays regular at the endpoints of polynomial densities.
                let mut lowered = |left| match shape.lower(left) {
                    Some(s) => trace.bind(Primitive::Special(BetaDensity(s)), &[&x]),
                    None => trace.bind(Scalar(0., dtype), &[]),
                };
                let left = lowered(true)?;
                let right = lowered(false)?;
                let delta = trace.bind(Sub, &[&left, &right])?;
                let scale = if a == 1. && b == 1. {
                    trace.read(Output)?
                } else {
                    trace.bind(Scalar(a + b - 1., dtype), &[])?
                };
                return trace.bind(Mul, &[&scale, &delta]);
            }
            let one = trace.bind(Scalar(1., dtype), &[])?;
            let y = trace.bind(Sub, &[&one, &x])?;
            let da = trace.bind(Scalar(a - 1., dtype), &[])?;
            let db = trace.bind(Scalar(b - 1., dtype), &[])?;
            let left = if a == 1. {
                da
            } else {
                trace.bind(Primitive::Div, &[&da, &x])?
            };
            let right = if b == 1. {
                db
            } else {
                trace.bind(Primitive::Div, &[&db, &y])?
            };
            let delta = trace.bind(Sub, &[&left, &right])?;
            trace.bind(Mul, &[&delta, &trace.read(Output)?])
        }
        LogNdtr => trace.bind(Primitive::Special(LogNdtrSlope), &[&trace.read(Input(0))?]),
        LogNdtrSlope => {
            let ratio = trace.read(Output)?;
            let total = trace.bind(
                Primitive::Special(LogNdtrRemainder),
                &[&trace.read(Input(0))?],
            )?;
            let negative = trace.bind(Neg, &[&ratio])?;
            trace.bind(Mul, &[&negative, &total])
        }
        LogNdtrRemainder => {
            let ratio = trace.bind(Primitive::Special(LogNdtrSlope), &[&trace.read(Input(0))?])?;
            let product = trace.bind(Mul, &[&ratio, &trace.read(Output)?])?;
            let one = trace.bind(Scalar(1., dtype), &[])?;
            trace.bind(Sub, &[&one, &product])
        }
    }
}
