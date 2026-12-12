//! Primal-side expressions for diagonal linear maps. The builder only
//! receives primal values. Neither directions nor seeds can be captured.
use super::{Primitive, TensorSpec, invalid};
use crate::Result;
use crate::autograd::{LocalOp, UnaryRule};
use crate::cpu_backend::numerics::Unary;

#[derive(Clone, Copy, Debug)]
pub(in crate::autograd) enum Source {
    Input(usize),
    Output,
}

pub(in crate::autograd) fn unary_op(rule: &UnaryRule) -> Option<Primitive> {
    Some(match rule.forward()?.0 {
        LocalOp::Power(p) => Primitive::Powf(p),
        LocalOp::Exp => Primitive::Exp,
        LocalOp::Sqrt => Primitive::Sqrt,
        LocalOp::Numeric(Unary::Special(op)) => Primitive::Special(op),
        LocalOp::Numeric(Unary::Sin) => Primitive::Sin,
        LocalOp::Numeric(Unary::Cos) => Primitive::Cos,
        LocalOp::Numeric(Unary::Sigmoid) => Primitive::Sigmoid,
        LocalOp::Numeric(Unary::Tanh) => Primitive::Tanh,
        _ => return None,
    })
}

pub(in crate::autograd) fn polar(angle: bool) -> Primitive {
    if angle {
        Primitive::Atan2
    } else {
        Primitive::Hypot
    }
}

pub(in crate::autograd) fn supports(op: &Primitive) -> bool {
    use Primitive::*;
    matches!(
        op,
        Special(_)
            | Sin
            | Cos
            | Exp
            | Log
            | Tanh
            | Sigmoid
            | Sqrt
            | Powf(_)
            | Div
            | Pow
            | Atan2
            | Hypot
            | Mean(..)
    )
}

/// Coefficient for one active operand occurrence. Binary operands are
/// broadcast by the primitives. Mean scales the result of a linear sum.
/// Reading only the values requested here also supports partial tapes.
pub(in crate::autograd) fn coefficient<V>(
    op: &Primitive,
    position: usize,
    input: &TensorSpec,
    mut read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    use Primitive::*;
    use Source::*;
    if position >= op.arity() {
        return Err(invalid(op.name(), position, "invalid operand position"));
    }
    let scalar = |n| Scalar(n, input.dtype);
    match op {
        Special(function) => super::special::slope(*function, input.dtype, read, bind),
        Atan2 | Hypot => {
            // Let a = y/s and b = x/s. Any fixed positive scale cancels
            // analytically, including in higher derivatives. Halving first
            // avoids overflow even at MAX, and the normal floor keeps the
            // smallest subnormal input visible after rescaling.
            let y = read(Input(0))?;
            let x = read(Input(1))?;
            let half = bind(scalar(0.5), &[])?;
            let hy = bind(Mul, &[&y, &half])?;
            let hx = bind(Mul, &[&x, &half])?;
            let radius = bind(Hypot, &[&hy, &hx])?;
            let floor = match input.dtype {
                crate::DType::F32 => f32::MIN_POSITIVE as f64,
                _ => f64::MIN_POSITIVE,
            };
            let tiny = bind(scalar(floor), &[])?;
            let safe = bind(Hypot, &[&radius, &tiny])?;
            let scale = bind(StopGradient, &[&safe])?;
            let a = bind(Div, &[&y, &scale])?;
            let b = bind(Div, &[&x, &scale])?;
            let r = bind(Hypot, &[&a, &b])?;
            // Both partials are undefined at (0, 0). Preserve IEEE NaN.
            if matches!(op, Hypot) {
                return bind(Div, &[if position == 0 { &a } else { &b }, &r]);
            }
            let numerator = if position == 0 { b } else { bind(Neg, &[&a])? };
            let unit = bind(Div, &[&numerator, &r])?;
            let partial = bind(Div, &[&unit, &r])?;
            bind(Div, &[&partial, &scale])
        }
        Sin => bind(Cos, &[&read(Input(0))?]),
        Cos => {
            let sin = bind(Sin, &[&read(Input(0))?])?;
            bind(Neg, &[&sin])
        }
        Exp => read(Output),
        Log | Sqrt | Div => {
            let numerator = match op {
                Div if position == 1 => bind(Neg, &[&read(Output)?])?,
                Sqrt => bind(scalar(0.5), &[])?,
                _ => bind(scalar(1.), &[])?,
            };
            let denominator = read(match op {
                Div => Input(1),
                Sqrt => Output,
                _ => Input(0),
            })?;
            bind(Div, &[&numerator, &denominator])
        }
        Sigmoid | Tanh => {
            // The complement 1 - sigmoid(x) can round to zero while the
            // derivative remains representable. Use sigmoid(-x) instead.
            // tanh(x) = 2 * sigmoid(2*x) - 1.
            let x = read(Input(0))?;
            let tanh = matches!(op, Tanh);
            let z = if tanh { bind(Add, &[&x, &x])? } else { x };
            let neg = bind(Neg, &[&z])?;
            let left = bind(Sigmoid, &[&z])?;
            let right = bind(Sigmoid, &[&neg])?;
            let slope = bind(Mul, &[&left, &right])?;
            if tanh {
                let four = bind(scalar(4.), &[])?;
                bind(Mul, &[&slope, &four])
            } else {
                Ok(slope)
            }
        }
        Powf(p @ (0. | 1.)) => bind(scalar(*p), &[]),
        Powf(p) => {
            let scale = bind(scalar(*p), &[])?;
            let power = bind(Powf(*p - 1.), &[&read(Input(0))?])?;
            bind(Mul, &[&scale, &power])
        }
        Pow if position == 0 => {
            let exponent = read(Input(1))?;
            let one = bind(scalar(1.), &[])?;
            let previous = bind(Sub, &[&exponent, &one])?;
            let power = bind(Pow, &[&read(Input(0))?, &previous])?;
            bind(Mul, &[&exponent, &power])
        }
        Pow => {
            let log = bind(Log, &[&read(Input(0))?])?;
            bind(Mul, &[&read(Output)?, &log])
        }
        Mean(axes, _) => {
            let count = axes.iter().try_fold(1usize, |n, &axis| {
                n.checked_mul(input.shape.dims()[axis])
                    .ok_or(crate::Error::ShapeElementCountOverflow)
            })?;
            bind(scalar(1. / count as f64), &[])
        }
        _ => Err(invalid(op.name(), position, "missing coefficient rule")),
    }
}
