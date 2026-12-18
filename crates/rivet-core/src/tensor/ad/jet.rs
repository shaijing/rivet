//! Univariate Taylor propagation. Internally term k is the k-th derivative,
//! so the product rule uses binomial coefficients. The same terms can be
//! viewed as shared JVP prefixes for primitives without a direct recurrence.
use super::{
    Context, DiffValue, Tangent,
    api::{input_specs, specs, validate},
    invalid,
    linear::zeros,
};
use crate::{Result, Tensor, TransformFrame};

/// Push derivatives of a curve through f, returning (f(x), derivatives).
/// series[k-1] is x^(k)(0), with the same structure as x.
pub fn jet<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    series: &[I],
) -> Result<(O, Vec<O>)> {
    jet_with_options(f, x, series, true)
}

/// Set factorial_scaled to false to pass and receive ordinary polynomial
/// coefficients instead of derivatives. The function runs exactly once.
pub fn jet_with_options<I: DiffValue, O: DiffValue>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    series: &[I],
    factorial_scaled: bool,
) -> Result<(O, Vec<O>)> {
    let xs = x.tensors();
    let expected = input_specs(&xs)?;
    if series.is_empty() {
        let y = f(x)?;
        specs(&y.tensors())?;
        return Ok((y, Vec::new()));
    }
    let mut inputs: Vec<_> = xs.into_iter().map(|t| vec![t]).collect();
    let mut factors = vec![1.];
    let mut factor = 1f64;
    for (i, row) in series.iter().enumerate() {
        let terms = row.tensors();
        validate(&terms, &expected)?;
        if !factorial_scaled {
            factor *= (i + 1) as f64;
        }
        if !factor.is_finite() {
            return Err(invalid("Taylor scaling exceeds f64 range"));
        }
        factors.push(factor);
        for (column, t) in inputs.iter_mut().zip(terms) {
            column.push(scale(t, factor)?);
        }
    }
    Context::series(series.len(), |frames| {
        let lifted = inputs
            .into_iter()
            .map(|row| pack(row, frames))
            .collect::<Result<_>>()?;
        let ys = f(&I::from_tensors(lifted)?)?.tensors();
        specs(&ys)?;
        Context::outside_series(|_| {
            let mut rows = vec![Vec::with_capacity(ys.len()); series.len() + 1];
            for y in ys {
                for ((row, t), &k) in rows.iter_mut().zip(unpack(&y, frames)?).zip(&factors) {
                    row.push(if t.dtype().is_float() {
                        scale(t, 1. / k)?
                    } else {
                        t
                    });
                }
            }
            let mut it = rows.into_iter().map(O::from_tensors);
            let primal = it
                .next()
                .ok_or_else(|| invalid("missing Taylor primal"))??;
            Ok((primal, it.collect::<Result<_>>()?))
        })
    })
}

// Row j of the next layer shares row j+1 of the previous layer as its
// derivative. This needs a triangle of references, not a binary tree.
pub(super) fn pack(mut row: Vec<Tensor>, frames: &[TransformFrame]) -> Result<Tensor> {
    for &frame in frames {
        row = row
            .windows(2)
            .map(|pair| {
                pair[0]
                    .clone()
                    .lift_ad(frame, Tangent::Value(pair[1].clone()))
            })
            .collect::<Result<_>>()?;
    }
    row.pop().ok_or_else(|| invalid("empty Taylor series"))
}
pub(super) fn unpack(x: &Tensor, frames: &[TransformFrame]) -> Result<Vec<Tensor>> {
    let mut current = x.clone();
    let mut terms = Vec::with_capacity(frames.len() + 1);
    for (i, &frame) in frames.iter().enumerate().rev() {
        let (mut primal, d) = current.split_ad(frame);
        for &lower in frames[..i].iter().rev() {
            primal = primal.split_ad(lower).0
        }
        terms.push(primal.clone());
        current = match d {
            Tangent::Zero => {
                let zero = zeros(primal.spec())?;
                terms.resize(frames.len() + 1, zero);
                return Ok(terms);
            }
            Tangent::Value(t) => t,
            Tangent::Linear(_) => return Err(invalid("unexpected symbolic Taylor direction")),
        };
    }
    terms.push(current);
    Ok(terms)
}

pub(super) fn linear<const N: usize>(
    xs: [&Tensor; N],
    frames: &[TransformFrame],
    apply: impl FnOnce([&Tensor; N]) -> Result<Tensor>,
    tangent: impl Fn([&Tensor; N], [Tangent; N], Tensor) -> Result<Tangent>,
) -> Result<Tensor> {
    let columns = xs
        .iter()
        .map(|x| unpack(x, frames))
        .collect::<Result<Vec<_>>>()?;
    let base = std::array::from_fn(|j| &columns[j][0]);
    let z = apply(base)?;
    if !z.dtype().is_float() {
        return Ok(z);
    }
    let mut row = vec![z.clone()];
    for (i, _) in frames.iter().enumerate() {
        let dx = std::array::from_fn(|j| Tangent::Value(columns[j][i + 1].clone()));
        row.push(match tangent(base, dx, z.clone())? {
            Tangent::Value(t) => t,
            Tangent::Zero => zeros(z.spec())?,
            Tangent::Linear(_) => return Err(invalid("unexpected symbolic Taylor output")),
        });
    }
    pack(row, frames)
}
fn scale(t: Tensor, factor: f64) -> Result<Tensor> {
    if factor == 1. {
        Ok(t)
    } else {
        t.affine(factor, 0.)
    }
}

// Compute sum_k choose(n,k) term(k), updating weights incrementally.
fn convolution(
    n: usize,
    start: usize,
    mut term: impl FnMut(usize) -> Result<Tensor>,
) -> Result<Tensor> {
    let mut acc = None;
    let mut weight = 1.;
    for k in 0..=n {
        if k >= start {
            let v = scale(term(k)?, weight)?;
            acc = Some(match acc {
                None => v,
                Some(t) => Tensor::add(&t, &v)?,
            });
        }
        weight *= (n - k) as f64 / (k + 1) as f64;
    }
    acc.ok_or_else(|| invalid("empty Taylor convolution"))
}
pub(super) fn bilinear(
    x: &[Tensor],
    y: &[Tensor],
    f: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Vec<Tensor>> {
    (0..x.len())
        .map(|n| convolution(n, 0, |k| f(&x[k], &y[n - k])))
        .collect()
}
pub(super) fn divide(x: &[Tensor], y: &[Tensor]) -> Result<Vec<Tensor>> {
    let mut z = vec![x[0].div(&y[0])?];
    for n in 1..x.len() {
        let rest = convolution(n, 1, |k| y[k].mul(&z[n - k]))?;
        z.push(x[n].sub(&rest)?.div(&y[0])?);
    }
    Ok(z)
}
pub(super) fn exp(x: &[Tensor], minus_one: bool) -> Result<Vec<Tensor>> {
    let mut z = vec![x[0].exp()?];
    for n in 1..x.len() {
        z.push(convolution(n - 1, 0, |k| x[k + 1].mul(&z[n - 1 - k]))?);
    }
    if minus_one {
        z[0] = x[0].expm1()?;
    }
    Ok(z)
}
pub(super) fn log(x: &[Tensor], plus_one: bool) -> Result<Vec<Tensor>> {
    let mut y = x[..x.len() - 1].to_vec();
    if plus_one {
        y[0] = y[0].affine(1., 1.)?;
    }
    let mut z = vec![if plus_one { x[0].log1p()? } else { x[0].log()? }];
    z.extend(divide(&x[1..], &y)?);
    Ok(z)
}
pub(super) fn sincos(x: &[Tensor], cosine: bool, hyperbolic: bool) -> Result<Vec<Tensor>> {
    let (mut s, mut c) = if hyperbolic {
        (vec![x[0].sinh()?], vec![x[0].cosh()?])
    } else {
        (vec![x[0].sin()?], vec![x[0].cos()?])
    };
    for n in 1..x.len() {
        s.push(convolution(n - 1, 0, |k| x[k + 1].mul(&c[n - 1 - k]))?);
        let term = convolution(n - 1, 0, |k| x[k + 1].mul(&s[n - 1 - k]))?;
        c.push(if hyperbolic { term } else { term.neg()? });
    }
    Ok(if cosine { c } else { s })
}

pub(super) fn power(x: &[Tensor], p: f64, primal: Tensor) -> Result<Vec<Tensor>> {
    // Integer powers have regular derivatives even at zero.
    if p >= 0. && p.fract() == 0. && p <= u32::MAX as f64 {
        let mut n = p as u32;
        let mut base = x.to_vec();
        let mut out: Option<Vec<Tensor>> = None;
        while n != 0 {
            if n & 1 == 1 {
                out = Some(if let Some(y) = out {
                    bilinear(&y, &base, Tensor::mul)?
                } else {
                    base.clone()
                });
            }
            n >>= 1;
            if n != 0 {
                base = bilinear(&base, &base, Tensor::mul)?;
            }
        }
        let mut z = match out {
            Some(y) => y,
            None => vec![x[0].zeros_like()?; x.len()],
        };
        z[0] = primal;
        return Ok(z);
    }
    // x z' = p x' z for z = x^p.
    let mut z = vec![primal];
    for n in 1..x.len() {
        let rhs = convolution(n - 1, 0, |k| {
            let weight = p - (n - 1 - k) as f64 / (k + 1) as f64;
            scale(x[k + 1].mul(&z[n - 1 - k])?, weight)
        })?;
        z.push(rhs.div(&x[0])?);
    }
    Ok(z)
}

// If dy/dx = a + b*y + c*y², then y'(t) = x'(t) * (a + b*y(t) + c*y(t)²).
// Compute each slope coefficient once, including for non-linear input curves.
pub(super) fn quadratic_slope(
    x: &[Tensor],
    value: Tensor,
    [a, b, c]: [f64; 3],
) -> Result<Vec<Tensor>> {
    let mut y = vec![value];
    let mut slope = Vec::with_capacity(x.len() - 1);
    for n in 0..x.len() - 1 {
        let square = convolution(n, 0, |k| y[k].mul(&y[n - k]))?;
        let mut coeff = square.affine(c, if n == 0 { a } else { 0. })?;
        if b != 0. {
            coeff = coeff.add(&scale(y[n].clone(), b)?)?;
        }
        slope.push(coeff);
        y.push(convolution(n, 0, |k| x[k + 1].mul(&slope[n - k]))?);
    }
    Ok(y)
}

pub(super) fn sigmoid(x: &[Tensor]) -> Result<Vec<Tensor>> {
    quadratic_slope(x, x[0].sigmoid()?, [0., 1., -1.])
}
pub(super) fn softplus(x: &[Tensor]) -> Result<Vec<Tensor>> {
    let s = sigmoid(&x[..x.len() - 1])?;
    let mut y = vec![x[0].softplus()?];
    y.extend(bilinear(&x[1..], &s, Tensor::mul)?);
    Ok(y)
}
pub(super) fn silu(x: &[Tensor]) -> Result<Vec<Tensor>> {
    let mut y = bilinear(x, &sigmoid(x)?, Tensor::mul)?;
    y[0] = x[0].silu()?;
    Ok(y)
}
