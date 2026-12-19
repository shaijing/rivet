use crate::tensor::ad::rules::*;

fn select(mask: &Tensor, t: Tangent, left: bool) -> Result<Tangent> {
    t.map(Op::Select {
        mask: mask.clone(),
        left,
    })
}

rule!(Custom, Elu(1, f64), |[x], [dx], a, z| {
    let positive = x.gt(&x.zeros_like()?)?;
    let factor = positive.where_cond(&x.ones_like()?, &z.affine(1., a)?)?;
    dx.map(Op::Mul(factor))
});
local_rule!(NanToNum(1,(f64,Option<f64>,Option<f64>)), |[x],[dx],a,z|
    select(&x.is_finite()?,dx,true));
rule!(
    Custom,
    MaskedSoftmax(2, usize),
    |[x, m], [dx, _dm], a, z| softmax(x, &z, dx, a, false)
);
local_rule!(Clamp<T:TensorElement>(1,(T,T)), |[x],[dx],a,z|select(&x.eq(&z)?,dx,true));
macro_rules! clamp {
    ($($id:ident),+) => {$(
        local_rule!($id<T:TensorElement>(1,T), |[x],[dx],a,z|select(&x.eq(&z)?,dx,true));
    )+};
}
clamp!(MinimumScalar, MaximumScalar, ClampMin, ClampMax);
fn extremum(x: &Tensor, y: &Tensor, z: &Tensor, dx: Tangent, dy: Tangent) -> Result<Tangent> {
    let a = x.eq(z)?;
    let b = y.eq(z)?;
    let scale = x.eq(y)?.to_dtype(x.dtype())?.affine(-0.5, 1.)?;
    select(&a, dx, true)?
        .add(select(&b, dy, true)?)?
        .map(Op::Mul(scale))
}
local_rule!(Minimum(2, ()), |[x, y], [dx, dy], a, z| extremum(
    x, y, &z, dx, dy
));
local_rule!(Maximum(2, ()), |[x, y], [dx, dy], a, z| extremum(
    x, y, &z, dx, dy
));

pub(super) fn expand(x: &Tensor, dx: Tangent, z: &Tensor) -> Result<Tangent> {
    if x.shape() == z.shape() {
        Ok(dx)
    } else {
        dx.map(Op::Broadcast(x.shape().clone(), z.shape().clone()))
    }
}
fn safe(x: &Tensor) -> Result<Tensor> {
    x.eq(&x.zeros_like()?)?.where_cond(&x.ones_like()?, x)
}
rule!(Custom, Atan2(2, ()), |[x, y], [dx, dy], a, z| {
    let denom = x.square()?.broadcast_add(&y.square()?)?;
    expand(x, dx, &z)?
        .map(Op::Mul(y.clone()))?
        .add(expand(y, dy, &z)?.map(Op::Mul(x.neg()?))?)?
        .map(Op::Div(denom))
});
rule!(Custom, Hypot(2, ()), |[x, y], [dx, dy], a, z| {
    expand(x, dx, &z)?
        .map(Op::Mul(x.clone()))?
        .add(expand(y, dy, &z)?.map(Op::Mul(y.clone()))?)?
        .map(Op::Div(safe(&z)?))
});
local_rule!(Fmod(2, ()), |[x, y], [dx, dy], a, z| expand(x, dx, &z)?
    .add(
        expand(y, dy, &z)?.map(Op::Mul(x.broadcast_div(y)?.trunc()?.neg()?))?
    ));
local_rule!(Remainder(2, ()), |[x, y], [dx, dy], a, z| expand(
    x, dx, &z
)?
.add(
    expand(y, dy, &z)?.map(Op::Mul(x.broadcast_div(y)?.floor()?.neg()?))?
));
rule!(Custom, Powi(2, ()), |[x, y], [dx, _dy], a, z| {
    let n = y.to_dtype(x.dtype())?;
    let coeff = x.broadcast_pow(&n.affine(1., -1.)?)?.broadcast_mul(&n)?;
    let zero = n.broadcast_as(z.shape())?.eq(&z.zeros_like()?)?;
    expand(x, dx, &z)?.map(Op::Mul(zero.where_cond(&z.zeros_like()?, &coeff)?))
});

local_rule!(NormL1(1, ()), |[x], [dx], a, z| reduce(
    x,
    dx.map(Op::Mul(x.sign()?))?,
    &all_axes(x),
    false,
    false
));
rule!(
    Custom,
    VectorNorm(1, (usize, f64, bool)),
    |[x], [dx], a, z| {
        let (axis, p, keep) = a;
        if p == 0. {
            Ok(Tangent::Zero)
        } else {
            let norm = if keep { z.clone() } else { z.unsqueeze(axis)? };
            // For even p use the odd polynomial directly. sign(x) * abs(x)
            // would lose the derivative at a zero component of a nonzero vector.
            let coeff = if p >= 2. && p % 2. == 0. {
                let ratio = x.broadcast_div(&safe(&norm)?)?;
                if p == 2. { ratio } else { ratio.powf(p - 1.)? }
            } else if p.is_infinite() {
                let abs = x.abs()?;
                let mask = abs
                    .eq(&norm.broadcast_as(x.shape())?)?
                    .to_dtype(x.dtype())?;
                mask.broadcast_div(&safe(&mask.sum_keepdim(axis)?)?)?
                    .mul(&x.sign()?)?
            } else {
                let abs = x.abs()?;
                let weight = safe(&abs)?.broadcast_div(&safe(&norm)?)?.powf(p - 1.)?;
                abs.eq(&abs.zeros_like()?)?
                    .where_cond(&abs.zeros_like()?, &weight)?
                    .mul(&x.sign()?)?
            };
            reduce(x, dx.map(Op::Mul(coeff))?, &[axis as isize], keep, false)
        }
    }
);
formula!(Normalize(1, (usize, f64, f64)), |[x], a| {
    let n = x.vector_norm(a.0, a.1, true)?;
    let eps = n.ones_like()?.affine(a.2, 0.)?;
    x.broadcast_div(&safe(&n.maximum(&eps)?)?)
});
formula!(CosineSimilarity(2, (usize, f64)), |[x, y], a| {
    let shape = x.broadcast_mul(y)?.shape().clone();
    let u = x.broadcast_as(&shape)?.normalize(a.0, 2., a.1)?;
    let v = y.broadcast_as(&shape)?.normalize(a.0, 2., a.1)?;
    u.mul(&v)?.sum(a.0)
});
formula!(Cov(1, (usize, usize)), |[x], a| {
    if x.rank() == 1 {
        x.var_dims(&[0], false, a.1)
    } else {
        let centered = x
            .broadcast_sub(&x.mean_keepdim(a.0)?)?
            .movedim(a.0 as isize, -1)?;
        centered
            .broadcast_matmul(&centered.t()?)?
            .affine(1. / (x.dim(a.0)? as f64 - a.1 as f64), 0.)
    }
});

local_rule!(Dequantize(3,(Option<isize>,DType)), |[x,s,q],[_dx,ds,_dq],a,z| {
    let coeff=x.dequantize(&s.ones_like()?,q,a.0,a.1)?;
    let mut dims=vec![1;x.rank()];
    if let Some(axis)=a.0 {let i=x.normalize_axis(axis)?;dims[i]=x.dim(i)?;}
    let shape=Shape::from(dims);
    ds.map(Op::Cast(s.dtype(),a.1))?.map(Op::Reshape(s.shape().clone(),shape.clone()))?
        .map(Op::Broadcast(shape,x.shape().clone()))?.map(Op::Mul(coeff))
});
impl JvpRule<p::QuantizeDynamic, [&Tensor; 1], Option<isize>> for Custom {
    fn apply(
        op: p::QuantizeDynamic,
        [x]: [&Tensor; 1],
        axis: Option<isize>,
        frame: TransformFrame,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (codes, scale, zero) = Context::with_parent(|| bind(op, [x.split_ad(frame).0], axis))?;
        if x.elem_count() == 0 {
            return Ok((codes, scale, zero));
        }
        let ds = calibration(x, axis)?;
        Ok((codes, scale.lift_ad(frame, ds.split_ad(frame).1)?, zero))
    }
}

impl JetRule<p::QuantizeDynamic, [&Tensor; 1], Option<isize>> for Recurrence {
    fn apply_jet(
        op: p::QuantizeDynamic,
        [x]: [&Tensor; 1],
        axis: Option<isize>,
        f: TransformFrame,
        _: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (codes, scale, zero) = Context::with_parent(|| bind(op, [jet::split(x, f).0], axis))?;
        if x.elem_count() == 0 {
            return Ok((codes, scale, zero));
        }
        Ok((codes, jet::rebase(scale, &calibration(x, axis)?, f)?, zero))
    }
}

fn calibration(x: &Tensor, axis: Option<isize>) -> Result<Tensor> {
    let axis = axis.map(|a| x.normalize_axis(a)).transpose()?;
    let dims: Vec<_> = all_axes(x)
        .into_iter()
        .filter(|&d| Some(d as usize) != axis)
        .collect();
    let x = x.to_dtype(DType::F64)?;
    let hi = x.max_dims(&dims, false)?.clamp_min(0f64)?;
    let lo = x.min_dims(&dims, false)?.clamp_max(0f64)?;
    let span = hi.sub(&lo)?;
    let ds = span
        .eq(&span.zeros_like()?)?
        .where_cond(&span.zeros_like()?, &span.affine(1. / 255., 0.)?)?;
    Ok(ds)
}
