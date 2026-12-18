//! Cauchy products and differential identities over ordinary coefficients.
//! Degree zero is always present. None represents an exact zero coefficient.
use super::{lift, scale, split};
use crate::{Result, Tensor, TransformFrame};

type Coeff = Option<Tensor>;

#[derive(Clone)]
pub(in crate::tensor::ad) struct Polynomial {
    pub(in crate::tensor::ad) base: Tensor,
    pub(in crate::tensor::ad) terms: Vec<Coeff>,
}

impl Polynomial {
    pub(in crate::tensor::ad) fn new(base: Tensor) -> Self {
        Self {
            base,
            terms: Vec::new(),
        }
    }
    pub(in crate::tensor::ad) fn read(x: &Tensor, f: TransformFrame, k: usize) -> Self {
        let (base, series) = split(x, f);
        Self {
            base: base.clone(),
            terms: (0..k).map(|i| series.term(i).cloned()).collect(),
        }
    }
    pub(in crate::tensor::ad) fn get(&self, n: usize) -> Option<&Tensor> {
        if n == 0 {
            Some(&self.base)
        } else {
            self.terms[n - 1].as_ref()
        }
    }
    pub(in crate::tensor::ad) fn finish(self, f: TransformFrame) -> Result<Tensor> {
        lift(self.base, self.terms, f)
    }
    fn active(&self) -> impl Iterator<Item = (usize, &Tensor)> {
        std::iter::once((0, &self.base)).chain(
            self.terms
                .iter()
                .enumerate()
                .filter_map(|(i, t)| Some((i + 1, t.as_ref()?))),
        )
    }
}

pub(in crate::tensor::ad) fn accumulate(acc: &mut Coeff, v: Tensor) -> Result<()> {
    *acc = Some(match acc.take() {
        Some(t) => t.add(&v)?,
        None => v,
    });
    Ok(())
}

pub(super) fn bilinear(
    x: &Polynomial,
    y: &Polynomial,
    f: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Polynomial> {
    let order = x.terms.len();
    debug_assert_eq!(order, y.terms.len());
    let base = f(&x.base, &y.base)?;
    let mut terms = vec![None; order];
    let right: Vec<_> = y.active().collect();
    for (i, a) in x.active() {
        for &(j, b) in &right {
            if i + j > order {
                break;
            }
            if i + j != 0 {
                accumulate(&mut terms[i + j - 1], f(a, b)?)?
            }
        }
    }
    Ok(Polynomial { base, terms })
}

// Coefficient n of integral(x' * slope) is sum_j j/n x_j slope_{n-j}.
fn integral_term(x: &Polynomial, slope: &Polynomial, n: usize) -> Result<Coeff> {
    let mut acc = None;
    for j in 1..=n {
        if let (Some(a), Some(b)) = (x.get(j), slope.get(n - j)) {
            accumulate(&mut acc, scale(a.mul(b)?, j as f64 / n as f64)?)?;
        }
    }
    Ok(acc)
}

pub(in crate::tensor::ad) fn integrate(
    x: &Polynomial,
    slope: &Polynomial,
    base: Tensor,
) -> Result<Polynomial> {
    let terms = (1..=x.terms.len())
        .map(|n| integral_term(x, slope, n))
        .collect::<Result<_>>()?;
    Ok(Polynomial { base, terms })
}

pub(super) fn divide(x: &Polynomial, y: &Polynomial) -> Result<Polynomial> {
    let mut z = Polynomial::new(x.base.div(&y.base)?);
    for n in 1..=x.terms.len() {
        let mut residual = x.get(n).cloned();
        for j in 1..=n {
            if let (Some(a), Some(b)) = (y.get(j), z.get(n - j)) {
                let p = a.mul(b)?;
                residual = Some(match residual {
                    Some(t) => t.sub(&p)?,
                    None => p.neg()?,
                });
            }
        }
        z.terms.push(residual.map(|t| t.div(&y.base)).transpose()?);
    }
    Ok(z)
}

pub(super) fn exp(x: &Polynomial, minus_one: bool) -> Result<Polynomial> {
    let mut z = Polynomial::new(x.base.exp()?);
    for n in 1..=x.terms.len() {
        z.terms.push(integral_term(x, &z, n)?);
    }
    if minus_one {
        z.base = x.base.expm1()?
    }
    Ok(z)
}

pub(super) fn log(x: &Polynomial, plus_one: bool) -> Result<Polynomial> {
    let (base, denom) = if plus_one {
        (x.base.log1p()?, x.base.affine(1., 1.)?)
    } else {
        (x.base.log()?, x.base.clone())
    };
    // x z' = x'. Isolate n x0 z_n.
    let mut z = Polynomial::new(base);
    for n in 1..=x.terms.len() {
        let mut rest = x.get(n).cloned();
        for j in 1..n {
            if let (Some(a), Some(b)) = (x.get(n - j), z.get(j)) {
                accumulate(&mut rest, scale(a.mul(b)?, -(j as f64) / n as f64)?)?;
            }
        }
        z.terms.push(rest.map(|t| t.div(&denom)).transpose()?);
    }
    Ok(z)
}

pub(super) fn sincos(x: &Polynomial, cosine: bool, hyperbolic: bool) -> Result<Polynomial> {
    let (s, c) = if hyperbolic {
        (x.base.sinh()?, x.base.cosh()?)
    } else {
        (x.base.sin()?, x.base.cos()?)
    };
    let (mut s, mut c) = (Polynomial::new(s), Polynomial::new(c));
    for n in 1..=x.terms.len() {
        s.terms.push(integral_term(x, &c, n)?);
        let term = integral_term(x, &s, n)?;
        c.terms.push(if hyperbolic {
            term
        } else {
            term.map(|t| t.neg()).transpose()?
        });
    }
    Ok(if cosine { c } else { s })
}

pub(super) fn power(x: &Polynomial, p: f64, primal: Tensor) -> Result<Polynomial> {
    // Integer powers are regular even at a zero expansion point.
    if p >= 0. && p.fract() == 0. && p <= u32::MAX as f64 {
        let mut n = p as u32;
        let mut base = x.clone();
        let mut out = None;
        while n != 0 {
            if n & 1 == 1 {
                out = Some(match out {
                    Some(y) => bilinear(&y, &base, Tensor::mul)?,
                    None => base.clone(),
                });
            }
            n >>= 1;
            if n != 0 {
                base = bilinear(&base, &base, Tensor::mul)?
            }
        }
        let terms = out.map_or_else(|| vec![None; x.terms.len()], |y| y.terms);
        return Ok(Polynomial {
            base: primal,
            terms,
        });
    }
    // x z' = p x' z for z = x^p.
    let mut z = Polynomial::new(primal);
    for n in 1..=x.terms.len() {
        let mut rhs = None;
        for j in 1..=n {
            let weight = (p * j as f64 - (n - j) as f64) / n as f64;
            if weight != 0.
                && let (Some(a), Some(b)) = (x.get(j), z.get(n - j))
            {
                accumulate(&mut rhs, scale(a.mul(b)?, weight)?)?;
            }
        }
        z.terms.push(rhs.map(|t| t.div(&x.base)).transpose()?);
    }
    Ok(z)
}

// y' = x' (a + b y + c y²). Cache the slope once per degree.
pub(super) fn quadratic_slope(
    x: &Polynomial,
    value: Tensor,
    [a, b, c]: [f64; 3],
) -> Result<Polynomial> {
    let mut first = value.square()?.affine(c, a)?;
    if b != 0. {
        first = first.add(&scale(value.clone(), b)?)?
    }
    let mut slope = Polynomial::new(first);
    let mut y = Polynomial::new(value);
    for n in 1..=x.terms.len() {
        y.terms.push(integral_term(x, &slope, n)?);
        if n == x.terms.len() {
            break;
        }
        let mut coeff = None;
        for j in 0..=n / 2 {
            if let (Some(u), Some(v)) = (y.get(j), y.get(n - j)) {
                let weight = if j * 2 == n { c } else { 2. * c };
                accumulate(&mut coeff, scale(u.mul(v)?, weight)?)?;
            }
        }
        if b != 0.
            && let Some(t) = y.get(n)
        {
            accumulate(&mut coeff, scale(t.clone(), b)?)?
        }
        slope.terms.push(coeff);
    }
    Ok(y)
}

pub(super) fn sigmoid(x: &Polynomial) -> Result<Polynomial> {
    quadratic_slope(x, x.base.sigmoid()?, [0., 1., -1.])
}
pub(super) fn softplus(x: &Polynomial) -> Result<Polynomial> {
    integrate(x, &sigmoid(x)?, x.base.softplus()?)
}
pub(super) fn silu(x: &Polynomial) -> Result<Polynomial> {
    let mut y = bilinear(x, &sigmoid(x)?, Tensor::mul)?;
    y.base = x.base.silu()?;
    Ok(y)
}
