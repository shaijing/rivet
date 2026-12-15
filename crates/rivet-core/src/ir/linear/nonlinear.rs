//! Primal-side expressions for diagonal linear maps. The builder only
//! receives primal values. Neither directions nor seeds can be captured.
use super::{JvpRule, Primitive, TensorSpec, invalid};
use crate::Result;
use crate::autograd::{LocalOp, UnaryRule};
use crate::cpu_backend::numerics::Unary;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Source {
    Input(usize),
    Output,
}

pub(crate) fn unary_op(rule: &UnaryRule) -> Option<Primitive> {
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

pub(crate) fn polar(angle: bool) -> Primitive {
    if angle {
        Primitive::Atan2
    } else {
        Primitive::Hypot
    }
}

/// Classify a single input before requesting any primal values.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Partial {
    Zero,
    Identity,
    Scale,
}

/// A formula sees only primal operands and the existing output. The same
/// expression is instantiated for SSA IDs and for an eager tape.
pub(crate) trait Diagonal {
    fn partial(_op: &Primitive, _position: usize) -> Partial {
        Partial::Scale
    }

    fn coefficient<V>(ctx: SlopeContext<'_, V>) -> Result<V>;
}

pub(crate) struct SlopeContext<'a, V> {
    pub op: &'a Primitive,
    pub position: usize,
    pub input: &'a TensorSpec,
    pub read: &'a mut dyn FnMut(Source) -> Result<V>,
    pub bind: &'a mut dyn FnMut(Primitive, &[&V]) -> Result<V>,
}

pub(crate) type Slope<V> = fn(SlopeContext<'_, V>) -> Result<V>;

pub(crate) fn apply<V>(
    slope: Slope<V>,
    op: &Primitive,
    position: usize,
    input: &TensorSpec,
    mut read: impl FnMut(Source) -> Result<V>,
    mut bind: impl FnMut(Primitive, &[&V]) -> Result<V>,
) -> Result<V> {
    if position >= op.arity() {
        return Err(invalid(op.name(), position, "invalid operand position"));
    }
    slope(SlopeContext {
        op,
        position,
        input,
        read: &mut read,
        bind: &mut bind,
    })
}

pub(crate) fn coefficient(
    op: &Primitive,
    position: usize,
    input: &TensorSpec,
    read: impl FnMut(Source) -> Result<crate::Tensor>,
    bind: impl FnMut(Primitive, &[&crate::Tensor]) -> Result<crate::Tensor>,
) -> Result<crate::Tensor> {
    let JvpRule::Diagonal { eager, .. } = op.rule().jvp else {
        return Err(invalid(op.name(), position, "missing coefficient rule"));
    };
    apply(eager, op, position, input, read, bind)
}

pub(crate) struct PolarSlope;

impl Diagonal for PolarSlope {
    fn coefficient<V>(
        SlopeContext {
            op,
            position,
            input,
            read,
            bind,
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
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
}

pub(crate) struct ExtremaSlope;

impl Diagonal for ExtremaSlope {
    fn coefficient<V>(
        SlopeContext {
            position,
            read,
            bind,
            ..
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        use Source::*;
        // Match eager extrema: ignore one NaN and split ties (including
        // signed zeros and pairs of NaNs) equally between operands.
        let out = read(Output)?;
        let both_nan = bind(Ne, &[&out, &out])?;
        let mut selected = |i| {
            let x = read(Input(i))?;
            let equal = bind(Eq, &[&x, &out])?;
            bind(Add, &[&equal, &both_nan])
        };
        let own = selected(position)?;
        let other = selected(1 - position)?;
        let count = bind(Add, &[&own, &other])?;
        bind(Div, &[&own, &count])
    }
}

pub(crate) struct QuotientSlope;

impl Diagonal for QuotientSlope {
    fn coefficient<V>(
        SlopeContext {
            op,
            position,
            input,
            read,
            bind,
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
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
}

pub(crate) struct SigmoidSlope;

impl Diagonal for SigmoidSlope {
    fn coefficient<V>(
        SlopeContext {
            op,
            input,
            read,
            bind,
            ..
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        use Source::*;
        let scalar = |n| Scalar(n, input.dtype);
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
}

pub(crate) struct ReductionSlope;

impl Diagonal for ReductionSlope {
    fn coefficient<V>(
        SlopeContext {
            op,
            input,
            read,
            bind,
            ..
        }: SlopeContext<'_, V>,
    ) -> Result<V> {
        use Primitive::*;
        use Source::*;
        let (Min(axes, keep) | Max(axes, keep)) = op else {
            unreachable!("registered primitive family")
        };
        // A reduction propagates NaNs and shares a cotangent between
        // all equal extrema, not between branches of a pairwise tree.
        let x = read(Input(0))?;
        let mut result = read(Output)?;
        if !keep {
            let mut dims = input.shape.dims().to_vec();
            for &axis in axes {
                dims[axis] = 1;
            }
            result = bind(Reshape(dims.into()), &[&result])?;
        }
        let matched = bind(Eq, &[&x, &result])?;
        let nan = bind(Ne, &[&x, &x])?;
        let selected = bind(Add, &[&matched, &nan])?;
        let count = bind(Sum(axes.clone(), true), &[&selected])?;
        bind(Div, &[&selected, &count])
    }
}
