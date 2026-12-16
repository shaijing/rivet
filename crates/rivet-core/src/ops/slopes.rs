//! Coefficient formulas shared by related primitive families.
use super::trace::{Operand, Source, Trace};
use crate::{Result, ir::Primitive};

pub(super) struct Polar<V> {
    pub y: V,
    pub x: V,
    pub radius: V,
    pub scale: V,
}

pub(super) fn normalized_polar<T: Trace>(
    trace: &mut T,
    input: &crate::ir::TensorSpec,
) -> Result<Polar<T::Value>> {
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
    Ok(Polar {
        y: a,
        x: b,
        radius: r,
        scale,
    })
}

pub(super) fn extrema_slope<T: Trace>(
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

pub(super) fn sigmoid_slope<T: Trace>(trace: &mut T, z: T::Value) -> Result<T::Value> {
    use Primitive::*;
    // The complement 1 - sigmoid(x) can round to zero while the
    // derivative remains representable. Use sigmoid(-x) instead.
    let neg = trace.bind(Neg, &[&z])?;
    let left = trace.bind(Sigmoid, &[&z])?;
    let right = trace.bind(Sigmoid, &[&neg])?;
    trace.bind(Mul, &[&left, &right])
}

pub(super) fn reduction_slope<T: Trace>(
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
