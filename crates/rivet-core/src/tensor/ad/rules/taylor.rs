//! Taylor identities over simpler primitives. The enclosing rule keeps
//! the published primitive's primal (including validation and rounding).
use super::*;

// As in JAX's deriv_prop, integrate the product of x'(t) and a known
// slope series. No first-order transform or replay of the user function.
fn integrate(
    x: &Tensor,
    slope: &Tensor,
    z: &Tensor,
    f: TransformFrame,
    k: usize,
) -> Result<Tensor> {
    Context::with_parent(|| {
        let x = jet::Polynomial::read(x, f, k);
        let s = jet::Polynomial::read(slope, f, k);
        jet::recurrences::integrate(&x, &s, z.clone())?.finish(f)
    })
}

macro_rules! slopes {
    ($($id:ident |$x:ident| $s:expr;)+) => {$(
        taylor!($id(1,()), |[$x],a,z,f,k| integrate($x,&$s,&z,f,k));
    )+};
}
slopes! {
    Asin |x| x.square()?.affine(-1.,1.)?.rsqrt()?;
    Acos |x| x.square()?.affine(-1.,1.)?.rsqrt()?.neg()?;
    Atan |x| x.square()?.affine(1.,1.)?.recip()?;
    Asinh |x| x.square()?.affine(1.,1.)?.rsqrt()?;
    Acosh |x| x.square()?.affine(1.,-1.)?.rsqrt()?;
    Atanh |x| x.square()?.affine(-1.,1.)?.recip()?;
    Erf |x| x.square()?.neg()?.exp()?.affine(std::f64::consts::FRAC_2_SQRT_PI,0.)?;
}
taylor!(Gelu(1, ()), |[x], a, z, f, k| {
    let c = std::f64::consts::FRAC_2_PI.sqrt();
    let u = x.mul(&x.square()?.affine(0.044715 * c, c)?)?;
    x.mul(&u.tanh()?.affine(0.5, 0.5)?)
});
taylor!(GeluErf(1, ()), |[x], a, z, f, k| {
    let scaled = x.affine(std::f64::consts::FRAC_1_SQRT_2, 0.)?;
    x.mul(&scaled.erf()?.affine(0.5, 0.5)?)
});
taylor!(Elu(1, f64), |[x], a, z, f, k| {
    let mask = x.gt(&x.zeros_like()?)?;
    let neg = mask.where_cond(&x.zeros_like()?, x)?;
    mask.where_cond(x, &neg.expm1()?.affine(a, 0.)?)
});
taylor!(RdivScalar<T:TensorElement>(1,T), |[x],a,z,f,k| x.recip()?.mul_scalar(a));
taylor!(Addmm(3, (f64, f64)), |[c, x, y], a, z, f, k| {
    super::matrix::update(c, x.matmul(y)?, a.0, a.1)
});

// Expand (base + delta)^p by generalized binomial coefficients. The
// falling factorial vanishes before a negative power of zero is needed
// for nonnegative integer exponents, including different p in each lane.
fn fixed_power(x: &Tensor, p: &Tensor, z: &Tensor, f: TransformFrame, k: usize) -> Result<Tensor> {
    let base = jet::split(x, f).0;
    let delta = x.sub(base)?.broadcast_as(z.shape())?;
    let mut power = delta.clone();
    let mut coeff = p.broadcast_as(z.shape())?;
    let mut sum = z.zeros_like()?;
    let at_zero = base.eq(&base.zeros_like()?)?.broadcast_as(z.shape())?;
    for i in 1..=k {
        // delta has zero constant coefficient. If its current power
        // vanishes modulo t^(k+1), so do all higher powers.
        if power.trace_frame() != Some(f) {
            break;
        }
        let exponent = p.affine(1., -(i as f64))?.broadcast_as(z.shape())?;
        // A zero coefficient can have a nonzero outer derivative with
        // respect to p. Protect only the undefined power at a zero base.
        let unused = at_zero.logical_and(&coeff.eq(&coeff.zeros_like()?)?)?;
        let exponent = unused.where_cond(&exponent.zeros_like()?, &exponent)?;
        let factor = base.broadcast_pow(&exponent)?.mul(&coeff)?;
        sum = sum.add(&power.mul(&factor)?)?;
        if i < k {
            power = power.mul(&delta)?;
            coeff = coeff.mul(&exponent)?.affine(1. / (i + 1) as f64, 0.)?;
        }
    }
    Ok(sum)
}
taylor!(Pow(2, ()), |[x, y], a, z, f, k| {
    if matches!(jet::split(y, f).1, jet::TaylorSeries::ZeroSeries) {
        fixed_power(x, y, &z, f, k)
    } else {
        x.log()?.mul(y)?.exp()
    }
});
taylor!(Powi(2, ()), |[x, y], a, z, f, k| fixed_power(
    x,
    &y.to_dtype(x.dtype())?,
    &z,
    f,
    k
));
taylor!(Atan2(2, ()), |[x, y], a, z, f, k| {
    let shape = z.shape();
    let (x, y) = (x.broadcast_as(shape)?, y.broadcast_as(shape)?);
    let denom = x.square()?.add(&y.square()?)?;
    let left = integrate(&x, &y.div(&denom)?, &z, f, k)?;
    let right = integrate(&y, &x.div(&denom)?, &z, f, k)?;
    left.sub(&right)
});

fn safe(x: &Tensor) -> Result<Tensor> {
    x.eq(&x.zeros_like()?)?.where_cond(&x.ones_like()?, x)
}
fn root(x: &Tensor, z: &Tensor) -> Result<Tensor> {
    let zero = z.eq(&z.zeros_like()?)?;
    let regular = zero.where_cond(&x.ones_like()?, x)?;
    zero.where_cond(&z.zeros_like()?, &regular.sqrt()?)
}
taylor!(Hypot(2, ()), |[x, y], a, z, f, k| {
    let s = safe(&z)?;
    let q = x
        .broadcast_div(&s)?
        .square()?
        .add(&y.broadcast_div(&s)?.square()?)?;
    root(&q, &z)?.mul(&s)
});
taylor!(Norm(1, ()), |[x], a, z, f, k| {
    let s = safe(&z)?;
    let q = x.broadcast_div(&s)?.square()?.sum_all()?;
    root(&q, &z)?.mul(&s)
});
taylor!(VectorNorm(1, (usize, f64, bool)), |[x], a, z, f, k| {
    let (axis, p, keep) = a;
    if p == 0. {
        Ok(z.clone())
    } else {
        let n = if keep { z.clone() } else { z.unsqueeze(axis)? };
        let s = safe(&n)?;
        let u = x.broadcast_div(&s)?;
        let out = if p.is_infinite() {
            let mask = x
                .abs()?
                .eq(&n.broadcast_as(x.shape())?)?
                .to_dtype(x.dtype())?;
            u.abs()?
                .mul(&mask)?
                .sum_keepdim(axis)?
                .div(&safe(&mask.sum_keepdim(axis)?)?)?
        } else {
            let powers = if p >= 2. && p % 2. == 0. {
                u.powf(p)?
            } else {
                let abs = u.abs()?;
                abs.eq(&abs.zeros_like()?)?
                    .where_cond(&abs.zeros_like()?, &safe(&abs)?.powf(p)?)?
            };
            safe(&powers.sum_keepdim(axis)?)?.powf(1. / p)?
        };
        let v = n
            .eq(&n.zeros_like()?)?
            .where_cond(&n.zeros_like()?, &out.mul(&s)?)?;
        if keep { Ok(v) } else { v.squeeze(axis) }
    }
});

// Shift by the primal so that exponentials are evaluated near zero.
// The backend supplies normalized weights even for masked lanes.
fn normalized(x: &Tensor, z: &Tensor, axis: usize, log: bool, f: TransformFrame) -> Result<Tensor> {
    let delta = x.sub(jet::split(x, f).0)?;
    let p = if log { z.exp()? } else { z.clone() };
    let unnormalized = delta.exp()?.mul(&p)?;
    let mass = unnormalized.sum_keepdim(axis)?;
    if log {
        delta.broadcast_sub(&mass.log()?)
    } else {
        unnormalized.broadcast_div(&safe(&mass)?)
    }
}
taylor!(Softmax(1, usize), |[x], a, z, f, k| normalized(
    x, &z, a, false, f
));
taylor!(LogSoftmax(1, usize), |[x], a, z, f, k| normalized(
    x, &z, a, true, f
));
taylor!(MaskedSoftmax(2, usize), |[x, m], a, z, f, k| normalized(
    x, &z, a, false, f
));

fn lse(x: &Tensor, z: &Tensor, axes: &[isize], keep: bool) -> Result<Tensor> {
    let mut shape = x.dims().to_vec();
    let mut unique = Vec::new();
    for &axis in axes {
        let d = x.normalize_axis(axis)?;
        shape[d] = 1;
        if !unique.contains(&(d as isize)) {
            unique.push(d as isize)
        }
    }
    if unique.is_empty() {
        return Ok(x.clone());
    }
    x.broadcast_sub(&z.reshape(shape)?)?
        .exp()?
        .sum_dims(&unique, keep)?
        .log()
}
taylor!(LogSumExpDims(1, (&[isize], bool)), |[x], a, z, f, k| lse(
    x, &z, a.0, a.1
));
taylor!(LogSumExp(1, &[usize]), |[x], a, z, f, k| lse(
    x,
    &z,
    &a.iter().map(|&i| i as isize).collect::<Vec<_>>(),
    false
));
taylor!(LogSumExpKeepdim(1, &[usize]), |[x], a, z, f, k| lse(
    x,
    &z,
    &a.iter().map(|&i| i as isize).collect::<Vec<_>>(),
    true
));

// Balanced products of truncated polynomials preserve all mixed terms
// even when several factors have zero primal values.
fn prod(x: &Tensor, z: &Tensor, axes: &[isize]) -> Result<Tensor> {
    if x.elem_count() == 0 {
        return Ok(z.clone());
    }
    let reduced = x.normalize_axes(axes)?;
    let width: usize = reduced.iter().map(|&i| x.dims()[i]).product();
    let order: Vec<_> = (0..x.rank())
        .filter(|i| !reduced.contains(i))
        .chain(reduced.iter().copied())
        .collect();
    let mut rows = x
        .permute(&order)?
        .reshape((x.elem_count() / width, width))?;
    while rows.dim(1)? > 1 {
        let n = rows.dim(1)?;
        let h = n / 2;
        let pairs = rows.narrow(1, 0, h)?.mul(&rows.narrow(1, h, h)?)?;
        rows = if n % 2 == 0 {
            pairs
        } else {
            Tensor::cat(&[&pairs, &rows.narrow(1, n - 1, 1)?], 1)?
        };
    }
    rows.reshape(z.shape())
}
taylor!(Prod(1, usize), |[x], a, z, f, k| prod(x, &z, &[a as isize]));
taylor!(ProdKeepdim(1, usize), |[x], a, z, f, k| prod(
    x,
    &z,
    &[a as isize]
));
taylor!(ProdAll(1, ()), |[x], a, z, f, k| prod(x, &z, &all_axes(x)));
taylor!(ProdDims(1, (&[isize], bool)), |[x], a, z, f, k| prod(
    x, &z, a.0
));

fn moment(
    x: &Tensor,
    z: &Tensor,
    axes: &[isize],
    keep: bool,
    c: usize,
    stddev: bool,
) -> Result<Tensor> {
    let n = x
        .normalize_axes(axes)?
        .iter()
        .map(|&i| x.dims()[i] as f64)
        .product::<f64>();
    let centered = x.broadcast_sub(&x.mean_dims(axes, true)?)?;
    let variance = centered
        .square()?
        .sum_dims(axes, keep)?
        .affine(1. / (n - c as f64), 0.)?;
    if stddev {
        root(&variance, z)
    } else {
        Ok(variance)
    }
}
macro_rules! moments {
    ($single:ident,$keep:ident,$dims:ident,$correction:ident,$std:literal) => {
        taylor!($single(1, usize), |[x], a, z, f, k| moment(
            x,
            &z,
            &[a as isize],
            false,
            1,
            $std
        ));
        taylor!($keep(1, usize), |[x], a, z, f, k| moment(
            x,
            &z,
            &[a as isize],
            true,
            1,
            $std
        ));
        taylor!($dims(1, (&[isize], bool, usize)), |[x], a, z, f, k| moment(
            x, &z, a.0, a.1, a.2, $std
        ));
        taylor!($correction(1, (usize, usize)), |[x], a, z, f, k| moment(
            x,
            &z,
            &[a.0 as isize],
            false,
            a.1,
            $std
        ));
    };
}
moments!(Var, VarKeepdim, VarDims, VarWithCorrection, false);
moments!(Std, StdKeepdim, StdDims, StdWithCorrection, true);
macro_rules! mean_pair {
    ($id:ident,$ty:ty,|$a:ident| $args:expr,$std:literal) => {
        impl JetRule<p::$id, [&Tensor; 1], $ty> for Recurrence {
            fn apply_jet(
                op: p::$id,
                [x]: [&Tensor; 1],
                $a: $ty,
                f: TransformFrame,
                _: usize,
            ) -> Result<(Tensor, Tensor)> {
                let (v, m) = Context::with_parent(|| bind(op, [jet::split(x, f).0], $a))?;
                let (axes, keep, c) = $args;
                let dv = moment(x, &v, axes, keep, c, $std)?;
                Ok((
                    jet::rebase(v, &dv, f)?,
                    jet::rebase(m, &x.mean_dims(axes, keep)?, f)?,
                ))
            }
        }
    };
}
mean_pair!(VarMean, usize, |a| (&[a as isize], false, 1), false);
mean_pair!(VarMeanDims, (&[isize], bool, usize), |a| a, false);
mean_pair!(StdMean, usize, |a| (&[a as isize], false, 1), true);
mean_pair!(StdMeanDims, (&[isize], bool, usize), |a| a, true);
