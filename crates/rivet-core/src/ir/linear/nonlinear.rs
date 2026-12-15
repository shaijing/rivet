//! Primal-side expressions for diagonal linear maps. The builder only
//! receives primal values. Neither directions nor seeds can be captured.
use super::{Primitive, TensorSpec, invalid};
use crate::autograd::{LocalOp, UnaryRule};
use crate::cpu_backend::numerics::Unary;
use crate::{
    Result, Tensor,
    ops::trace::{Operand, Source, Trace},
};

pub(crate) fn unary_op(rule: &UnaryRule) -> Option<Primitive> {
    Some(match rule.forward()?.0 {
        LocalOp::Log1p => Primitive::Log1p,
        LocalOp::Expm1 => Primitive::Expm1,
        LocalOp::Numeric(Unary::Asin) => Primitive::Asin,
        LocalOp::Numeric(Unary::Acos) => Primitive::Acos,
        LocalOp::Numeric(Unary::Atan) => Primitive::Atan,
        LocalOp::Numeric(Unary::Sinh) => Primitive::Sinh,
        LocalOp::Numeric(Unary::Cosh) => Primitive::Cosh,
        LocalOp::Numeric(Unary::Asinh) => Primitive::Asinh,
        LocalOp::Numeric(Unary::Acosh) => Primitive::Acosh,
        LocalOp::Numeric(Unary::Atanh) => Primitive::Atanh,
        LocalOp::Numeric(Unary::Deg2Rad) => Primitive::Deg2Rad,
        LocalOp::Numeric(Unary::Rad2Deg) => Primitive::Rad2Deg,
        LocalOp::Numeric(Unary::Softplus) => Primitive::Softplus,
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

pub(crate) fn polar(angle: bool) -> Primitive {
    if angle {
        Primitive::Atan2
    } else {
        Primitive::Hypot
    }
}

pub(crate) fn coefficient<T: Trace>(
    trace: &mut T,
    op: &Primitive,
    position: usize,
    input: &TensorSpec,
) -> Result<T::Value> {
    if position >= op.arity() {
        return Err(invalid(op.name(), position, "invalid operand position"));
    }
    op.rule().family.coefficient(
        trace,
        Operand {
            op,
            position,
            input,
        },
    )
}

/// Eager reverse rules supply their own statically typed primal readers.
pub(crate) struct EvalTrace<'a, R> {
    pub input: &'a TensorSpec,
    pub read: R,
}

impl<R: Fn(Source) -> Result<Tensor>> Trace for EvalTrace<'_, R> {
    type Value = Tensor;

    fn read(&self, source: Source) -> Result<Tensor> {
        (self.read)(source)
    }

    fn bind(&mut self, op: Primitive, args: &[&Tensor]) -> Result<Tensor> {
        let result = op.execute(args)?;
        if args.is_empty() && self.input.device.is_cuda() {
            result.to_device(&self.input.device)
        } else {
            Ok(result)
        }
    }
}

pub(crate) fn polar_slope<T: Trace>(
    trace: &mut T,
    Operand {
        op,
        position,
        input,
    }: Operand<'_>,
) -> Result<T::Value> {
    use Primitive::*;
    use Source::*;
    let scalar = |n| Scalar(n, input.dtype);
    // Let a = y/s and b = x/s. Any fixed positive scale cancels
    // analytically, including in higher derivatives. Halving first
    // avoids overflow even at MAX, and the normal floor keeps the
    // smallest subnormal input visible after rescaling.
    let y = trace.read(Input(0))?;
    let x = trace.read(Input(1))?;
    let half = trace.bind(scalar(0.5), &[])?;
    let hy = trace.bind(Mul, &[&y, &half])?;
    let hx = trace.bind(Mul, &[&x, &half])?;
    let radius = trace.bind(Hypot, &[&hy, &hx])?;
    let floor = match input.dtype {
        crate::DType::F32 => f32::MIN_POSITIVE as f64,
        _ => f64::MIN_POSITIVE,
    };
    let tiny = trace.bind(scalar(floor), &[])?;
    let safe = trace.bind(Hypot, &[&radius, &tiny])?;
    let scale = trace.bind(StopGradient, &[&safe])?;
    let a = trace.bind(Div, &[&y, &scale])?;
    let b = trace.bind(Div, &[&x, &scale])?;
    let r = trace.bind(Hypot, &[&a, &b])?;
    // Both partials are undefined at (0, 0). Preserve IEEE NaN.
    if matches!(op, Hypot) {
        return trace.bind(Div, &[if position == 0 { &a } else { &b }, &r]);
    }
    let numerator = if position == 0 {
        b
    } else {
        trace.bind(Neg, &[&a])?
    };
    let unit = trace.bind(Div, &[&numerator, &r])?;
    let partial = trace.bind(Div, &[&unit, &r])?;
    trace.bind(Div, &[&partial, &scale])
}
pub(crate) fn extrema_slope<T: Trace>(
    trace: &mut T,
    Operand { position, .. }: Operand<'_>,
) -> Result<T::Value> {
    use Primitive::*;
    use Source::*;
    // Match eager extrema: ignore one NaN and split ties (including
    // signed zeros and pairs of NaNs) equally between operands.
    let out = trace.read(Output)?;
    let both_nan = trace.bind(Ne, &[&out, &out])?;
    let mut selected = |i| {
        let x = trace.read(Input(i))?;
        let equal = trace.bind(Eq, &[&x, &out])?;
        trace.bind(Add, &[&equal, &both_nan])
    };
    let own = selected(position)?;
    let other = selected(1 - position)?;
    let count = trace.bind(Add, &[&own, &other])?;
    trace.bind(Div, &[&own, &count])
}
pub(crate) fn quotient_slope<T: Trace>(
    trace: &mut T,
    Operand {
        op,
        position,
        input,
    }: Operand<'_>,
) -> Result<T::Value> {
    use Primitive::*;
    use Source::*;
    let scalar = |n| Scalar(n, input.dtype);
    let numerator = match op {
        Div if position == 1 => trace.bind(Neg, &[&trace.read(Output)?])?,
        Sqrt => trace.bind(scalar(0.5), &[])?,
        _ => trace.bind(scalar(1.), &[])?,
    };
    let denominator = trace.read(match op {
        Div => Input(1),
        Sqrt => Output,
        _ => Input(0),
    })?;
    trace.bind(Div, &[&numerator, &denominator])
}
pub(crate) fn sigmoid_slope<T: Trace>(
    trace: &mut T,
    Operand { op, input, .. }: Operand<'_>,
) -> Result<T::Value> {
    use Primitive::*;
    use Source::*;
    let scalar = |n| Scalar(n, input.dtype);
    // The complement 1 - sigmoid(x) can round to zero while the
    // derivative remains representable. Use sigmoid(-x) instead.
    // tanh(x) = 2 * sigmoid(2*x) - 1.
    let x = trace.read(Input(0))?;
    let tanh = matches!(op, Tanh);
    let z = if tanh { trace.bind(Add, &[&x, &x])? } else { x };
    let neg = trace.bind(Neg, &[&z])?;
    let left = trace.bind(Sigmoid, &[&z])?;
    let right = trace.bind(Sigmoid, &[&neg])?;
    let slope = trace.bind(Mul, &[&left, &right])?;
    if tanh {
        let four = trace.bind(scalar(4.), &[])?;
        trace.bind(Mul, &[&slope, &four])
    } else {
        Ok(slope)
    }
}
pub(crate) fn reduction_slope<T: Trace>(
    trace: &mut T,
    Operand { op, input, .. }: Operand<'_>,
) -> Result<T::Value> {
    use Primitive::*;
    use Source::*;
    let (Min(axes, keep) | Max(axes, keep)) = op else {
        unreachable!("registered primitive family")
    };
    // A reduction propagates NaNs and shares a cotangent between
    // all equal extrema, not between branches of a pairwise tree.
    let x = trace.read(Input(0))?;
    let mut result = trace.read(Output)?;
    if !keep {
        let mut dims = input.shape.dims().to_vec();
        for &axis in axes {
            dims[axis] = 1;
        }
        result = trace.bind(Reshape(dims.into()), &[&result])?;
    }
    let matched = trace.bind(Eq, &[&x, &result])?;
    let nan = trace.bind(Ne, &[&x, &x])?;
    let selected = trace.bind(Add, &[&matched, &nan])?;
    let count = trace.bind(Sum(axes.clone(), true), &[&selected])?;
    trace.bind(Div, &[&selected, &count])
}
