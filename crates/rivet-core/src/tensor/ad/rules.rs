//! Typed JVP rules. Operations on primal values and coefficients run one
//! frame down, so they remain visible to enclosing transformations.
use super::{Bilinear, Custom, JvpRule, Linear, Tangent, linear::Op};
use crate::{
    DType, Result, Shape, Tensor, TensorElement, TransformContext as Context, TransformFrame, bind,
    primitives as p,
};

use super::jet;
use super::{JetRule, Recurrence};

// Only the linear differential expression is shared with JVP. Nonlinear
// Taylor rules are defined separately in jet, never inside JVP dispatch.
macro_rules! jet_rule {
    (Linear, $id:ident $(<$generic:ident: $bound:path>)? ($n:literal, $params:ty),
        |[$($x:ident),+], [$($dx:ident),+], $arg:ident, $out:ident| $body:expr $(,)?) => {
        impl<'a $(, $generic: $bound)?> JetRule<p::$id, [&'a Tensor; $n], $params> for Linear {
            fn apply_jet(op: p::$id, inputs: [&'a Tensor; $n], $arg: $params,
                         frame: TransformFrame, order: usize) -> Result<Tensor> {
                Context::with_parent(|| jet::linear(inputs, frame, order,
                    |xs| bind(op, xs, $arg),
                    |[$($x),+], [$($dx),+], $out| {
                        let _ = (&[$($x),+], &$out);
                        $body
                    },
                ))
            }
        }
    };
    (Bilinear, $id:ident ($n:literal, $params:ty), $($rest:tt)*) => {
        impl JetRule<p::$id, [&Tensor; 2], $params> for Bilinear {
            fn apply_jet(op: p::$id, [x,y]: [&Tensor; 2], params: $params,
                         frame: TransformFrame, order: usize) -> Result<Tensor> {
                Context::with_parent(|| {
                    jet::product(x, y, frame, order, |u,v| bind(op,[u,v],params))
                })
            }
        }
    };
    (Custom, $($rest:tt)*) => {};
}

macro_rules! rule {
    ($strategy:ident, $id:ident $(<$generic:ident: $bound:path>)? ($n:literal, $params:ty),
        |[$($x:ident),+], [$($dx:ident),+], $arg:ident, $out:ident| $body:expr $(,)?) => {
        jet_rule!($strategy, $id $(<$generic: $bound>)? ($n, $params),
            |[$($x),+], [$($dx),+], $arg, $out| $body);
        impl<'a $(, $generic: $bound)?> JvpRule<p::$id, [&'a Tensor; $n], $params> for $strategy {
            fn apply(
                op: p::$id,
                inputs: [&'a Tensor; $n],
                $arg: $params,
                frame: TransformFrame,
            ) -> Result<Tensor> {
                let [$(($x, $dx)),+] = inputs.map(|v| v.split_ad(frame));
                let (value, tangent) = Context::with_parent(|| -> Result<_> {
                    let $out = bind(op, [$($x),+], $arg)?;
                    let tangent: Result<Tangent> = $body;
                    Ok(($out, tangent?))
                })?;
                value.lift_ad(frame, tangent)
            }
        }
    };
}

// Fixed selections, masks and piecewise affine operators have no
// cross-order terms. Apply their local linear map to each coefficient.
macro_rules! local_rule {
    ($($rule:tt)*) => {
        rule!(Custom, $($rule)*);
        jet_rule!(Linear, $($rule)*);
    };
}

// Evaluate a Taylor identity while preserving the backend's exact primal.
macro_rules! taylor {
    ($id:ident $(<$generic:ident: $bound:path>)? ($n:literal, $params:ty),
        |[$($x:ident),+], $arg:ident, $z:ident, $f:ident, $k:ident| $body:expr $(,)?) => {
        impl<'a $(, $generic: $bound)?> JetRule<p::$id, [&'a Tensor; $n], $params> for Recurrence {
            fn apply_jet(op: p::$id, inputs: [&'a Tensor; $n], $arg: $params,
                         $f: TransformFrame, $k: usize) -> Result<Tensor> {
                let $z = Context::with_parent(|| bind(op, inputs.map(|x| jet::split(x, $f).0), $arg))?;
                let [$($x),+] = inputs;
                let _ = (&[$($x),+], &$z, $k);
                let result: Result<Tensor> = $body;
                jet::rebase($z, &result?, $f)
            }
        }
    };
}

rule!(Linear, Add(2, ()), |[x, y], [dx, dy], a, z| dx.add(dy));
rule!(Linear, Sub(2, ()), |[x, y], [dx, dy], a, z| dx
    .add(dy.map(Op::Scale(-1.))?));
rule!(Linear, Neg(1, ()), |[x], [dx], a, z| dx.map(Op::Scale(-1.)));
rule!(Linear, Affine(1, (f64, f64)), |[x], [dx], a, z| dx
    .map(Op::Scale(a.0)));
rule!(Linear, AddScalar<T: TensorElement>(1, T), |[x], [dx], a, z| Ok(dx));
rule!(Linear, SubScalar<T: TensorElement>(1, T), |[x], [dx], a, z| Ok(dx));
rule!(Linear, RsubScalar<T: TensorElement>(1, T), |[x], [dx], a, z| dx.map(Op::Scale(-1.)));
rule!(Linear, MulScalar<T: TensorElement>(1, T), |[x], [dx], a, z|
    dx.map(Op::Mul(Tensor::full(a, (), x.device())?)));
rule!(Linear, DivScalar<T: TensorElement>(1, T), |[x], [dx], a, z|
    dx.map(Op::Div(Tensor::full(a, (), x.device())?)));
rule!(Custom, RdivScalar<T: TensorElement>(1, T), |[x], [dx], a, z|
    dx.map(Op::Mul(z.neg()?.div(x)?)));
rule!(Bilinear, Mul(2, ()), |[x, y], [dx, dy], a, z| {
    if x.id() == y.id() {
        // Shared primal does not imply a shared seed: f(x,y) can be called with (x,x).
        dx.add(dy)?.map(Op::Mul(x.clone()))
    } else {
        dx.map(Op::Mul(y.clone()))?.add(dy.map(Op::Mul(x.clone()))?)
    }
});
rule!(Bilinear, Dot(2, ()), |[x, y], [dx, dy], a, z| dx
    .map(Op::Dot(y.clone()))?
    .add(dy.map(Op::Dot(x.clone()))?));
rule!(Custom, Div(2, ()), |[x, y], [dx, dy], a, z| dx
    .add(dy.map(Op::Mul(z.neg()?))?)?
    .map(Op::Div(y.clone())));
rule!(Custom, Pow(2, ()), |[x, y], [dx, dy], a, z| {
    let left = if matches!(dx, Tangent::Zero) {
        dx
    } else {
        // Only 0^0 needs a protected exponent. At positive bases and
        // y=0 the partial derivative in x is zero but d²/dxdy is 1/x.
        let zero = x
            .eq(&x.zeros_like()?)?
            .logical_and(&y.eq(&y.zeros_like()?)?)?;
        let exponent = zero.where_cond(&y.zeros_like()?, &y.affine(1., -1.)?)?;
        dx.map(Op::Mul(y.mul(&x.pow(&exponent)?)?))?
    };
    if matches!(dy, Tangent::Zero) {
        Ok(left)
    } else {
        left.add(dy.map(Op::Mul(z.mul(&x.log()?)?))?)
    }
});
rule!(Custom, Powf(1, f64), |[x], [dx], a, z| {
    if a == 0. {
        Ok(Tangent::Zero)
    } else {
        dx.map(Op::Mul(x.powf(a - 1.)?.affine(a, 0.)?))
    }
});
rule!(Custom, PowiScalar(1, u32), |[x], [dx], a, z| {
    if a == 0 {
        Ok(Tangent::Zero)
    } else {
        dx.map(Op::Mul(x.powi_scalar(a - 1)?.affine(a as f64, 0.)?))
    }
});

fn product(x: &Tensor, y: &Tensor, dx: Tangent, dy: Tangent, batch: bool) -> Result<Tangent> {
    let a = dx.map(Op::Matmul {
        other: y.clone(),
        shape: x.shape().clone(),
        left: true,
        batch,
    })?;
    let b = dy.map(Op::Matmul {
        other: x.clone(),
        shape: y.shape().clone(),
        left: false,
        batch,
    })?;
    a.add(b)
}
rule!(Bilinear, Matmul(2, ()), |[x, y], [dx, dy], a, z| product(
    x, y, dx, dy, false
));
rule!(
    Bilinear,
    BroadcastMatmul(2, ()),
    |[x, y], [dx, dy], a, z| product(x, y, dx, dy, true)
);
rule!(
    Custom,
    Addmm(3, (f64, f64)),
    |[s, x, y], [ds, dx, dy], a, z| product(x, y, dx, dy, false)?
        .map(Op::Scale(a.0))?
        .add(ds.map(Op::Scale(a.1))?)
);

macro_rules! unary {
    ($($id:ident |$x:ident, $z:ident| $coefficient:expr;)+) => {$(
        rule!(Custom, $id(1, ()), |[$x], [dx], a, $z| dx.map(Op::Mul($coefficient)));
    )+};
}
unary! {
    Exp |x, z| z.clone();
    Expm1 |x, z| x.exp()?;
    Log |x, z| x.recip()?;
    Log1p |x, z| x.affine(1., 1.)?.recip()?;
    Recip |x, z| z.square()?.neg()?;
    Sqrt |x, z| z.recip()?.affine(0.5, 0.)?;
    Rsqrt |x, z| z.powi_scalar(3)?.affine(-0.5, 0.)?;
    Sin |x, z| x.cos()?;
    Cos |x, z| x.sin()?.neg()?;
    Tan |x, z| z.square()?.affine(1., 1.)?;
    Asin |x, z| x.square()?.affine(-1., 1.)?.rsqrt()?;
    Acos |x, z| x.square()?.affine(-1., 1.)?.rsqrt()?.neg()?;
    Atan |x, z| x.square()?.affine(1., 1.)?.recip()?;
    Sinh |x, z| x.cosh()?;
    Cosh |x, z| x.sinh()?;
    Tanh |x, z| z.square()?.affine(-1., 1.)?;
    Asinh |x, z| x.square()?.affine(1., 1.)?.rsqrt()?;
    Acosh |x, z| x.square()?.affine(1., -1.)?.rsqrt()?;
    Atanh |x, z| x.square()?.affine(-1., 1.)?.recip()?;
    Sigmoid |x, z| z.mul(&z.affine(-1., 1.)?)?;
    Softplus |x, z| x.sigmoid()?;
    Silu |x, z| {
        let s = x.sigmoid()?;
        s.mul(&x.mul(&s.affine(-1., 1.)?)?.affine(1., 1.)?)?
    };
    Erf |x, z| x.square()?.neg()?.exp()?.affine(std::f64::consts::FRAC_2_SQRT_PI, 0.)?;

    GeluErf |x, z| {
        let cdf = x.affine(std::f64::consts::FRAC_1_SQRT_2, 0.)?.erf()?.affine(0.5, 0.5)?;
        cdf.add(&x.mul(&x.square()?.affine(-0.5, 0.)?.exp()?)?.affine(1./std::f64::consts::TAU.sqrt(), 0.)?)?
    };
    Gelu |x, z| {
        let k = std::f64::consts::FRAC_2_PI.sqrt();
        let sq = x.square()?;
        let t = x.mul(&sq.affine(0.044715*k, k)?)?.tanh()?;
        let dt = t.square()?.affine(-1., 1.)?.mul(&sq.affine(3.*0.044715*k, k)?)?;
        t.add(&x.mul(&dt)?)?.affine(0.5, 0.5)?
    };
}
local_rule!(Deg2Rad(1, ()), |[x], [dx], a, z| dx
    .map(Op::Scale(1f64.to_radians())));
local_rule!(Rad2Deg(1, ()), |[x], [dx], a, z| dx
    .map(Op::Scale(1f64.to_degrees())));

macro_rules! reshape {
    ($($id:ident($p:ty)),+) => {$(
        rule!(Linear, $id(1, $p), |[x], [dx], a, z| dx.map(Op::Reshape(x.shape().clone(), z.shape().clone())));
    )+};
}
reshape!(
    ReshapeInfer(&[i128]),
    ViewInfer(&[i128]),
    Squeeze(usize),
    Unsqueeze(usize),
    SqueezeAll(()),
    SqueezeDims(&[isize]),
    UnsqueezeDims(&[isize]),
    Flatten((usize, usize)),
    FlattenTo(usize),
    FlattenFrom(usize),
    FlattenAll(())
);
rule!(Linear, Reshape<S: Into<Shape>>(1, S), |[x], [dx], a, z|
    dx.map(Op::Reshape(x.shape().clone(), z.shape().clone())));
rule!(Linear, View<S: Into<Shape>>(1, S), |[x], [dx], a, z|
    dx.map(Op::Reshape(x.shape().clone(), z.shape().clone())));
rule!(Linear, BroadcastAs<S: Into<Shape>>(1, S), |[x], [dx], a, z|
    dx.map(Op::Broadcast(x.shape().clone(), z.shape().clone())));
rule!(Linear, BroadcastLeft<S: Into<Shape>>(1, S), |[x], [dx], a, z|
    dx.map(Op::Broadcast(x.shape().clone(), z.shape().clone())));
rule!(Linear, Permute(1, &[usize]), |[x], [dx], a, z| dx
    .map(Op::Permute(a.to_vec())));
fn transpose(x: &Tensor, a: usize, b: usize) -> Op {
    let mut axes: Vec<_> = (0..x.rank()).collect();
    axes.swap(a, b);
    Op::Permute(axes)
}
rule!(Linear, T(1, ()), |[x], [dx], a, z| dx.map(transpose(
    x,
    x.rank() - 2,
    x.rank() - 1
)));
rule!(Linear, Transpose(1, (usize, usize)), |[x], [dx], a, z| dx
    .map(transpose(x, a.0, a.1)));
rule!(Linear, SwapDims(1, (usize, usize)), |[x], [dx], a, z| dx
    .map(transpose(x, a.0, a.1)));
rule!(Linear, Copy(1, ()), |[x], [dx], a, z| Ok(dx));
rule!(Linear, Contiguous(1, ()), |[x], [dx], a, z| Ok(dx));
rule!(Linear, ForceContiguous(1, ()), |[x], [dx], a, z| Ok(dx));
rule!(Linear, Cast(1, DType), |[x], [dx], a, z| {
    if a.is_float() {
        dx.map(Op::Cast(x.dtype(), a))
    } else {
        Ok(Tangent::Zero)
    }
});
rule!(
    Linear,
    Narrow(1, (usize, usize, usize)),
    |[x], [dx], a, z| dx.map(Op::Slice {
        axis: a.0,
        start: a.1,
        len: a.2,
        full: x.dim(a.0)?
    })
);
rule!(
    Linear,
    PadWithZeros(1, (usize, usize, usize)),
    |[x], [dx], a, z| dx.map(Op::Pad {
        axis: a.0,
        left: a.1,
        right: a.2,
        len: x.dim(a.0)?
    })
);
fn get(x: &Tensor, dx: Tangent, axis: usize, start: usize, z: &Tensor) -> Result<Tangent> {
    if x.rank() == 0 {
        return Ok(dx);
    }
    let mut dims = x.dims().to_vec();
    dims[axis] = 1;
    dx.map(Op::Slice {
        axis,
        start,
        len: 1,
        full: x.dim(axis)?,
    })?
    .map(Op::Reshape(dims.into(), z.shape().clone()))
}
rule!(Linear, Get(1, usize), |[x], [dx], a, z| get(
    x, dx, 0, a, &z
));
rule!(Linear, GetOnDim(1, (usize, usize)), |[x], [dx], a, z| get(
    x, dx, a.0, a.1, &z
));

fn reduce(x: &Tensor, dx: Tangent, axes: &[isize], keep: bool, mean: bool) -> Result<Tangent> {
    let axes = x
        .normalize_axes(axes)?
        .into_iter()
        .map(|a| a as isize)
        .collect();
    dx.map(Op::Reduce {
        shape: x.shape().clone(),
        axes,
        keep,
        mean,
    })
}
fn all_axes(x: &Tensor) -> Vec<isize> {
    (0..x.rank() as isize).collect()
}
rule!(Linear, SumAll(1, ()), |[x], [dx], a, z| reduce(
    x,
    dx,
    &all_axes(x),
    false,
    false
));
rule!(Linear, MeanAll(1, ()), |[x], [dx], a, z| reduce(
    x,
    dx,
    &all_axes(x),
    false,
    true
));
rule!(Linear, Sum(1, usize), |[x], [dx], a, z| reduce(
    x,
    dx,
    &[a as isize],
    false,
    false
));
rule!(Linear, Mean(1, usize), |[x], [dx], a, z| reduce(
    x,
    dx,
    &[a as isize],
    false,
    true
));
rule!(Linear, SumKeepdim(1, usize), |[x], [dx], a, z| reduce(
    x,
    dx,
    &[a as isize],
    true,
    false
));
rule!(Linear, MeanKeepdim(1, usize), |[x], [dx], a, z| reduce(
    x,
    dx,
    &[a as isize],
    true,
    true
));
rule!(Linear, SumDims(1, (&[isize], bool)), |[x], [dx], a, z| {
    reduce(x, dx, a.0, a.1, false)
});
rule!(Linear, MeanDims(1, (&[isize], bool)), |[x], [dx], a, z| {
    reduce(x, dx, a.0, a.1, true)
});

fn softmax(x: &Tensor, z: &Tensor, dx: Tangent, axis: usize, log: bool) -> Result<Tangent> {
    let prob = if log { z.exp()? } else { z.clone() };
    let mut dims = x.dims().to_vec();
    dims[axis] = 1;
    let weighted = dx.clone().map(Op::Mul(prob.clone()))?;
    let avg = reduce(x, weighted, &[axis as isize], true, false)?
        .map(Op::Broadcast(dims.into(), x.shape().clone()))?;
    let centered = dx.add(avg.map(Op::Scale(-1.))?)?;
    if log {
        Ok(centered)
    } else {
        centered.map(Op::Mul(prob))
    }
}
rule!(Custom, Softmax(1, usize), |[x], [dx], a, z| softmax(
    x, &z, dx, a, false
));
rule!(Custom, LogSoftmax(1, usize), |[x], [dx], a, z| softmax(
    x, &z, dx, a, true
));

fn logsumexp(x: &Tensor, dx: Tangent, z: &Tensor, axes: &[isize], keep: bool) -> Result<Tangent> {
    let mut dims = x.dims().to_vec();
    let mut unique = Vec::new();
    for &axis in axes {
        let d = x.normalize_axis(axis)?;
        dims[d] = 1;
        if !unique.contains(&(d as isize)) {
            unique.push(d as isize);
        }
    }
    if unique.is_empty() {
        return Ok(dx);
    }
    let weights = x.broadcast_sub(&z.reshape(dims)?)?.exp()?;
    reduce(x, dx.map(Op::Mul(weights))?, &unique, keep, false)
}
rule!(
    Custom,
    LogSumExpDims(1, (&[isize], bool)),
    |[x], [dx], a, z| logsumexp(x, dx, &z, a.0, a.1)
);
rule!(Custom, LogSumExp(1, &[usize]), |[x], [dx], a, z| logsumexp(
    x,
    dx,
    &z,
    &a.iter().map(|&d| d as isize).collect::<Vec<_>>(),
    false
));
rule!(Custom, LogSumExpKeepdim(1, &[usize]), |[x], [dx], a, z| {
    logsumexp(
        x,
        dx,
        &z,
        &a.iter().map(|&d| d as isize).collect::<Vec<_>>(),
        true,
    )
});

fn variance(
    x: &Tensor,
    dx: Tangent,
    axes: &[isize],
    keep: bool,
    correction: usize,
) -> Result<Tangent> {
    let count = x
        .normalize_axes(axes)?
        .into_iter()
        .map(|d| x.dims()[d] as f64)
        .product::<f64>();
    let mean = x.mean_dims(axes, true)?;
    let factor = x
        .broadcast_sub(&mean)?
        .affine(2. / (count - correction as f64), 0.)?;
    reduce(x, dx.map(Op::Mul(factor))?, axes, keep, false)
}
rule!(Custom, Var(1, usize), |[x], [dx], a, z| variance(
    x,
    dx,
    &[a as isize],
    false,
    1
));
rule!(Custom, VarKeepdim(1, usize), |[x], [dx], a, z| variance(
    x,
    dx,
    &[a as isize],
    true,
    1
));
rule!(
    Custom,
    VarDims(1, (&[isize], bool, usize)),
    |[x], [dx], a, z| variance(x, dx, a.0, a.1, a.2)
);

macro_rules! var_mean {
    ($id:ident, $params:ty, |$a:ident|$args:expr) => {
        impl JvpRule<p::$id, [&Tensor; 1], $params> for Custom {
            fn apply(
                op: p::$id,
                [input]: [&Tensor; 1],
                $a: $params,
                frame: TransformFrame,
            ) -> Result<(Tensor, Tensor)> {
                let (x, dx) = input.split_ad(frame);
                let (v, m, dv, dm) = Context::with_parent(|| -> Result<_> {
                    let (v, m) = bind(op, [x], $a)?;
                    let (axes, keep, correction) = $args;
                    let dv = variance(x, dx.clone(), axes, keep, correction)?;
                    let dm = reduce(x, dx, axes, keep, true)?;
                    Ok((v, m, dv, dm))
                })?;
                Ok((v.lift_ad(frame, dv)?, m.lift_ad(frame, dm)?))
            }
        }
    };
}
var_mean!(VarMean, usize, |a| (&[a as isize], false, 1));
var_mean!(VarMeanDims, (&[isize], bool, usize), |a| a);

local_rule!(WhereCond(3, ()), |[mask, x, y], [_dm, dx, dy], a, z| {
    math::expand(x, dx, &z)?
        .map(Op::Select {
            mask: mask.clone(),
            left: true,
        })?
        .add(math::expand(y, dy, &z)?.map(Op::Select {
            mask: mask.clone(),
            left: false,
        })?)
});

macro_rules! join {
    ($id:ident, $stack:literal) => {
        impl JetRule<p::$id, &[&Tensor], usize> for Linear {
            fn apply_jet(
                op: p::$id,
                inputs: &[&Tensor],
                axis: usize,
                frame: TransformFrame,
                order: usize,
            ) -> Result<Tensor> {
                Context::with_parent(|| {
                    let columns: Vec<_> = inputs.iter().map(|x| jet::split(x, frame)).collect();
                    let bases: Vec<_> = columns.iter().map(|v| v.0).collect();
                    let base = bind(op, bases.as_slice(), axis)?;
                    let mut terms = Vec::with_capacity(order);
                    let mut zeros = vec![None; columns.len()];
                    for i in 0..order {
                        if columns.iter().all(|(_, ts)| ts.term(i).is_none()) {
                            terms.push(None);
                            continue;
                        }
                        let mut args = Vec::with_capacity(columns.len());
                        for ((x, ts), zero) in columns.iter().zip(&mut zeros) {
                            args.push(match ts.term(i) {
                                Some(t) => t,
                                None => match zero {
                                    Some(z) => &*z,
                                    None => &*zero.insert(x.zeros_like()?),
                                },
                            });
                        }
                        terms.push(Some(bind(op, args.as_slice(), axis)?));
                    }
                    jet::lift(base, terms, frame)
                })
            }
        }

        impl JvpRule<p::$id, &[&Tensor], usize> for Linear {
            fn apply(
                op: p::$id,
                inputs: &[&Tensor],
                axis: usize,
                frame: TransformFrame,
            ) -> Result<Tensor> {
                let (xs, ds): (Vec<_>, Vec<_>) = inputs.iter().map(|x| x.split_ad(frame)).unzip();
                let (z, dz) = Context::with_parent(|| -> Result<_> {
                    let z = bind(op, xs.as_slice(), axis)?;
                    let mut dz = Tangent::Zero;
                    let mut left = 0;
                    for (x, mut dx) in xs.iter().zip(ds) {
                        let len = if $stack {
                            let mut dims = x.dims().to_vec();
                            dims.insert(axis, 1);
                            dx = dx.map(Op::Reshape(x.shape().clone(), dims.into()))?;
                            1
                        } else {
                            x.dim(axis)?
                        };
                        let right = z.dim(axis)? - left - len;
                        dz = dz.add(dx.map(Op::Pad {
                            axis,
                            left,
                            right,
                            len,
                        })?)?;
                        left += len;
                    }
                    Ok((z, dz))
                })?;
                z.lift_ad(frame, dz)
            }
        }
    };
}
join!(Cat, false);
join!(Stack, true);

macro_rules! split {
    ($id:ident, $params:ty) => {
        impl JetRule<p::$id, [&Tensor; 1], $params> for Linear {
            fn apply_jet(
                op: p::$id,
                [x]: [&Tensor; 1],
                a: $params,
                frame: TransformFrame,
                order: usize,
            ) -> Result<Vec<Tensor>> {
                Context::with_parent(|| {
                    let (base, ts) = jet::split(x, frame);
                    let parts = bind(op, [base], a)?;
                    let mut rows = vec![vec![None; order]; parts.len()];
                    for i in 0..order {
                        if let Some(t) = ts.term(i) {
                            for (row, part) in rows.iter_mut().zip(bind(op, [t], a)?) {
                                row[i] = Some(part);
                            }
                        }
                    }
                    parts
                        .into_iter()
                        .zip(rows)
                        .map(|(p, row)| jet::lift(p, row, frame))
                        .collect()
                })
            }
        }

        impl JvpRule<p::$id, [&Tensor; 1], $params> for Linear {
            fn apply(
                op: p::$id,
                [input]: [&Tensor; 1],
                a: $params,
                frame: TransformFrame,
            ) -> Result<Vec<Tensor>> {
                let (x, dx) = input.split_ad(frame);
                let axis = a.1;
                let pieces = Context::with_parent(|| -> Result<Vec<_>> {
                    let mut start = 0;
                    bind(op, [x], a)?
                        .into_iter()
                        .map(|y| {
                            let len = y.dim(axis)?;
                            let dy = dx.clone().map(Op::Slice {
                                axis,
                                start,
                                len,
                                full: x.dim(axis)?,
                            })?;
                            start += len;
                            Ok((y, dy))
                        })
                        .collect()
                })?;
                pieces
                    .into_iter()
                    .map(|(y, dy)| y.lift_ad(frame, dy))
                    .collect()
            }
        }
    };
}
split!(Chunk, (usize, usize));
split!(Split, (usize, usize));
split!(SplitWithSizes, (&[usize], usize));

rule!(Linear, Flip(1, &[usize]), |[x], [dx], a, z| dx
    .map(Op::Flip(a.to_vec())));
rule!(Linear, Cumsum(1, usize), |[x], [dx], a, z| dx
    .map(Op::Cumsum(a)));
local_rule!(LeakyRelu(1, f64), |[x], [dx], a, z| {
    let positive = x.gt(&x.zeros_like()?)?.to_dtype(x.dtype())?;
    dx.map(Op::Mul(positive.affine(1. - a, a)?))
});
rule!(Custom, Norm(1, ()), |[x], [dx], a, z| {
    // Choose a zero subgradient at the origin.
    let denom = z.eq(&z.zeros_like()?)?.where_cond(&z.ones_like()?, &z)?;
    let weighted = dx.map(Op::Mul(x.broadcast_div(&denom)?))?;
    reduce(x, weighted, &all_axes(x), false, false)
});

// Evaluate the published primitive for its exact primal and validation, then
// differentiate an equivalent expression made of smaller primitives.
macro_rules! formula {
    ($id:ident ($n:literal, $params:ty), |[$($x:ident),+], $arg:ident| $body:expr $(,)?) => {
        taylor!($id($n, $params), |[$($x),+], $arg, z, f, k| $body);
        impl JvpRule<p::$id, [&Tensor; $n], $params> for Custom {
            fn apply(
                op: p::$id,
                inputs: [&Tensor; $n],
                $arg: $params,
                frame: TransformFrame,
            ) -> Result<Tensor> {
                let primal = Context::with_parent(|| {
                    bind(op, inputs.map(|x| x.split_ad(frame).0), $arg)
                })?;
                let [$($x),+] = inputs;
                let result: Result<Tensor> = $body;
                primal.lift_ad(frame, result?.split_ad(frame).1)
            }
        }
    };
}
mod arrays;
mod collections;
mod math;
mod matrix;
mod reductions;
mod spatial;

local_rule!(Abs(1, ()), |[x], [dx], a, z| dx.map(Op::Mul(x.sign()?)));
local_rule!(Relu(1, ()), |[x], [dx], a, z| dx
    .map(Op::Mul(x.gt(&x.zeros_like()?)?.to_dtype(x.dtype())?)));
mod taylor;
