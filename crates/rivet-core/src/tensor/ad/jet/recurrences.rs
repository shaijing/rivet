//! Cauchy products and differential identities over ordinary coefficients.
//! Degree zero is always present. Positive degrees are stored only when active.

use std::collections::BTreeSet;

use crate::tensor::ad::jet::{JetTerms, lift, scale, split};
use crate::{Result, Tensor, TransformFrame};

type Coeff = Option<Tensor>;

// An analytic function of inputs with positive degrees S can only produce
// sums of members of S. Traverse these in increasing order without an
// order-sized bitmap. A degree-one seed reaches every degree.
pub(in crate::tensor::ad) fn reachable(x: &Polynomial) -> impl Iterator<Item = usize> + use<> {
    quotient_degrees(x, x)
}

#[derive(Clone)]
pub(in crate::tensor::ad) struct Polynomial {
    pub(in crate::tensor::ad) base: Tensor,
    pub(in crate::tensor::ad) terms: JetTerms,
    pub(in crate::tensor::ad) order: usize,
}
impl Polynomial {
    pub(in crate::tensor::ad) fn new(base: Tensor, order: usize) -> Self {
        Self {
            base,
            order,
            terms: JetTerms::new(),
        }
    }
    pub(in crate::tensor::ad) fn read(x: &Tensor, f: TransformFrame, order: usize) -> Self {
        let (base, s) = split(x, f);
        Self {
            base: base.clone(),
            order,
            terms: s.entries().clone(),
        }
    }
    pub(in crate::tensor::ad) fn get(&self, n: usize) -> Option<&Tensor> {
        if n == 0 {
            Some(&self.base)
        } else {
            self.terms.get(&n)
        }
    }
    pub(in crate::tensor::ad) fn put(&mut self, n: usize, t: Coeff) {
        if let Some(t) = t {
            self.terms.insert(n, t);
        }
    }
    pub(in crate::tensor::ad) fn finish(self, f: TransformFrame) -> Result<Tensor> {
        lift(self.base, self.terms, f)
    }
    pub(in crate::tensor::ad) fn active(&self) -> impl Iterator<Item = (usize, &Tensor)> {
        std::iter::once((0, &self.base)).chain(self.terms.iter().map(|(&n, x)| (n, x)))
    }
    fn affine(&self, a: f64, b: f64) -> Result<Self> {
        let mut y = Self::new(self.base.affine(a, b)?, self.order);
        for (&n, v) in &self.terms {
            y.terms.insert(n, scale(v.clone(), a)?);
        }
        Ok(y)
    }
}
pub(in crate::tensor::ad) fn accumulate(acc: &mut Coeff, v: Tensor) -> Result<()> {
    *acc = Some(match acc.take() {
        Some(t) => t.add(&v)?,
        None => v,
    });
    Ok(())
}
pub(in crate::tensor::ad) fn add_at(ts: &mut JetTerms, n: usize, v: Tensor) -> Result<()> {
    use std::collections::btree_map::Entry;
    match ts.entry(n) {
        Entry::Vacant(e) => {
            e.insert(v);
        }
        Entry::Occupied(mut e) => {
            let sum = e.get().add(&v)?;
            e.insert(sum);
        }
    }
    Ok(())
}

pub(super) fn bilinear(
    x: &Polynomial,
    y: &Polynomial,
    f: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Polynomial> {
    let mut z = Polynomial::new(f(&x.base, &y.base)?, x.order.min(y.order));
    for (i, a) in x.active() {
        if i > z.order {
            break;
        }
        for (j, b) in y.active() {
            if j > z.order - i {
                break;
            }
            if i + j != 0 {
                add_at(&mut z.terms, i + j, f(a, b)?)?
            }
        }
    }
    Ok(z)
}

// Coefficient n of integral(x' * slope) is sum_j j/n x_j slope_{n-j}.
fn integral_term(x: &Polynomial, slope: &Polynomial, n: usize) -> Result<Coeff> {
    let mut acc = None;
    for (&j, a) in x.terms.range(..=n) {
        if let Some(b) = slope.get(n - j) {
            accumulate(&mut acc, scale(a.mul(b)?, j as f64 / n as f64)?)?
        }
    }
    Ok(acc)
}
pub(in crate::tensor::ad) fn integrate(
    x: &Polynomial,
    slope: &Polynomial,
    base: Tensor,
) -> Result<Polynomial> {
    let mut z = Polynomial::new(base, x.order);
    for (&i, a) in &x.terms {
        for (j, b) in slope.active() {
            if j > x.order - i {
                break;
            }
            add_at(
                &mut z.terms,
                i + j,
                scale(a.mul(b)?, i as f64 / (i + j) as f64)?,
            )?;
        }
    }
    Ok(z)
}

// Numerator degrees enter only once. Each denominator degree may repeat.
pub(in crate::tensor::ad) fn quotient_degrees(
    x: &Polynomial,
    y: &Polynomial,
) -> impl Iterator<Item = usize> + use<> {
    let mut pending: BTreeSet<_> = x.terms.keys().chain(y.terms.keys()).copied().collect();
    let dense = y.terms.contains_key(&1);
    let steps: Vec<_> = if dense {
        vec![]
    } else {
        y.terms.keys().copied().collect()
    };
    let mut all = 1..=x.order;
    let order = x.order;
    std::iter::from_fn(move || {
        if dense {
            return all.next();
        }
        let n = pending.pop_first()?;
        for &j in &steps {
            if j > order - n {
                break;
            }
            pending.insert(n + j);
        }
        Some(n)
    })
}
pub(super) fn divide(x: &Polynomial, y: &Polynomial) -> Result<Polynomial> {
    let mut z = Polynomial::new(x.base.div(&y.base)?, x.order);
    for n in quotient_degrees(x, y) {
        let mut residual = x.get(n).cloned();
        for (&j, a) in y.terms.range(..=n) {
            if let Some(b) = z.get(n - j) {
                let p = a.mul(b)?;
                residual = Some(match residual {
                    Some(t) => t.sub(&p)?,
                    None => p.neg()?,
                });
            }
        }
        z.put(n, residual.map(|t| t.div(&y.base)).transpose()?);
    }
    Ok(z)
}
fn exponential(x: &Polynomial, base: Tensor) -> Result<Polynomial> {
    let mut z = Polynomial::new(base, x.order);
    for n in reachable(x) {
        z.put(n, integral_term(x, &z, n)?);
    }
    Ok(z)
}
pub(super) fn exp(x: &Polynomial, minus_one: bool) -> Result<Polynomial> {
    let mut z = exponential(x, x.base.exp()?)?;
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
    let mut z = Polynomial::new(base, x.order);
    for n in reachable(x) {
        let mut rest = x.get(n).cloned();
        for (&i, a) in x.terms.range(..n) {
            if let Some(b) = z.get(n - i) {
                accumulate(&mut rest, scale(a.mul(b)?, -((n - i) as f64) / n as f64)?)?
            }
        }
        z.put(n, rest.map(|t| t.div(&denom)).transpose()?);
    }
    Ok(z)
}
pub(super) fn sincos(x: &Polynomial, cosine: bool, hyperbolic: bool) -> Result<Polynomial> {
    let (s, c) = if hyperbolic {
        (x.base.sinh()?, x.base.cosh()?)
    } else {
        (x.base.sin()?, x.base.cos()?)
    };
    let (mut s, mut c) = (Polynomial::new(s, x.order), Polynomial::new(c, x.order));
    for n in reachable(x) {
        s.put(n, integral_term(x, &c, n)?);
        let t = integral_term(x, &s, n)?;
        c.put(
            n,
            if hyperbolic {
                t
            } else {
                t.map(|t| t.neg()).transpose()?
            },
        );
    }
    Ok(if cosine { c } else { s })
}

pub(super) fn power(x: &Polynomial, p: f64, primal: Tensor) -> Result<Polynomial> {
    if p >= 0. && p.fract() == 0. && p <= u32::MAX as f64 {
        let mut n = p as u32;
        let mut base = x.clone();
        let mut out = None;
        while n != 0 {
            if n & 1 == 1 {
                out = Some(match out {
                    Some(y) => bilinear(&y, &base, Tensor::mul)?,
                    None => base.clone(),
                })
            }
            n >>= 1;
            if n != 0 {
                base = bilinear(&base, &base, Tensor::mul)?
            }
        }
        let mut z = out.unwrap_or_else(|| Polynomial::new(primal.clone(), x.order));
        z.base = primal;
        return Ok(z);
    }
    // x z' = p x' z.
    let mut z = Polynomial::new(primal, x.order);
    for n in reachable(x) {
        let mut rhs = None;
        for (&j, a) in x.terms.range(..=n) {
            let weight = (p * j as f64 - (n - j) as f64) / n as f64;
            if weight != 0.
                && let Some(b) = z.get(n - j)
            {
                accumulate(&mut rhs, scale(a.mul(b)?, weight)?)?
            }
        }
        z.put(n, rhs.map(|t| t.div(&x.base)).transpose()?);
    }
    Ok(z)
}

// y' = x' (a + b y + c y²). Cache the slope once per reachable degree.
pub(super) fn quadratic_slope(
    x: &Polynomial,
    value: Tensor,
    [a, b, c]: [f64; 3],
) -> Result<Polynomial> {
    let mut first = value.square()?.affine(c, a)?;
    if b != 0. {
        first = first.add(&scale(value.clone(), b)?)?
    }
    let mut slope = Polynomial::new(first, x.order);
    let mut y = Polynomial::new(value, x.order);
    for n in reachable(x) {
        y.put(n, integral_term(x, &slope, n)?);
        if n == x.order {
            break;
        }
        let mut coeff = None;
        for (j, u) in y.active().take_while(|(j, _)| *j <= n / 2) {
            if let Some(v) = y.get(n - j) {
                accumulate(
                    &mut coeff,
                    scale(u.mul(v)?, if j * 2 == n { c } else { 2. * c })?,
                )?;
            }
        }
        if b != 0.
            && let Some(t) = y.get(n)
        {
            accumulate(&mut coeff, scale(t.clone(), b)?)?
        }
        slope.put(n, coeff);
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

// Integrate x' (a x² + b)^p for inverse trigonometric and hyperbolic functions.
pub(super) fn inverse_slope(
    x: &Polynomial,
    base: Tensor,
    a: f64,
    b: f64,
    p: f64,
    negative: bool,
) -> Result<Polynomial> {
    let d = bilinear(x, x, Tensor::mul)?.affine(a, b)?;
    let mut slope = power(
        &d,
        p,
        if p == -1. {
            d.base.recip()?
        } else {
            d.base.rsqrt()?
        },
    )?;
    if negative {
        slope = slope.affine(-1., 0.)?
    }
    integrate(x, &slope, base)
}
pub(super) fn erf(x: &Polynomial) -> Result<Polynomial> {
    let d = bilinear(x, x, Tensor::mul)?.affine(-1., 0.)?;
    let slope = exp(&d, false)?.affine(std::f64::consts::FRAC_2_SQRT_PI, 0.)?;
    integrate(x, &slope, x.base.erf()?)
}
pub(super) fn gelu(x: &Polynomial, exact: bool) -> Result<Polynomial> {
    let s = if exact {
        erf(&x.affine(std::f64::consts::FRAC_1_SQRT_2, 0.)?)?
    } else {
        let c = std::f64::consts::FRAC_2_PI.sqrt();
        let u = bilinear(
            x,
            &bilinear(x, x, Tensor::mul)?.affine(0.044715 * c, c)?,
            Tensor::mul,
        )?;
        quadratic_slope(&u, u.base.tanh()?, [1., 0., -1.])?
    };
    let mut z = bilinear(x, &s.affine(0.5, 0.5)?, Tensor::mul)?;
    z.base = if exact {
        x.base.gelu_erf()?
    } else {
        x.base.gelu()?
    };
    Ok(z)
}
pub(super) fn elu(x: &Polynomial, a: f64) -> Result<Polynomial> {
    let zero = x.base.zeros_like()?;
    let pos = x.base.gt(&zero)?;
    let mut z = exponential(x, pos.where_cond(&zero, &x.base)?.exp()?)?;
    for (&n, v) in &mut z.terms {
        *v = pos.where_cond(x.get(n).unwrap_or(&zero), &scale(v.clone(), a)?)?;
    }
    z.base = x.base.elu(a)?;
    Ok(z)
}

// For a mass M with M(0)=1, M (log M)' = M'. An exponential series
// already contains all reachable degrees, so reduction preserves the key set.
fn log_mass(mass: &JetTerms) -> Result<JetTerms> {
    let mut out = JetTerms::new();
    for (&n, t) in mass {
        let mut value = t.clone();
        for (&j, u) in mass.range(..n) {
            if let Some(v) = out.get(&(n - j)) {
                value = value.sub(&scale(u.mul(v)?, (n - j) as f64 / n as f64)?)?;
            }
        }
        out.insert(n, value);
    }
    Ok(out)
}

// w(t) = p(0) exp(x(t) - x(0)). Its reduced mass has constant term one.
// Use the backend's normalized weights so large logits and masks stay stable.
pub(in crate::tensor::ad) fn normalized(
    x: &Polynomial,
    z: &Tensor,
    axis: usize,
    logarithmic: bool,
) -> Result<Polynomial> {
    let w = exponential(x, if logarithmic { z.exp()? } else { z.clone() })?;
    let mut out = Polynomial::new(z.clone(), x.order);
    let mut mass = JetTerms::new();
    for (n, t) in w.terms {
        let m = t.sum_keepdim(axis)?;
        if !logarithmic {
            let mut v = t.sub(&z.broadcast_mul(&m)?)?;
            for (&j, u) in &mass {
                if let Some(p) = out.get(n - j) {
                    v = v.sub(&p.broadcast_mul(u)?)?;
                }
            }
            out.terms.insert(n, v);
        }
        mass.insert(n, m);
    }
    if logarithmic {
        for (n, correction) in log_mass(&mass)? {
            let v = match x.get(n) {
                Some(t) => t.broadcast_sub(&correction)?,
                None => correction.neg()?.broadcast_as(z.shape())?,
            };
            out.terms.insert(n, v);
        }
    }
    Ok(out)
}

pub(in crate::tensor::ad) fn logsumexp(
    x: &Polynomial,
    z: &Tensor,
    axes: &[isize],
    keep: bool,
) -> Result<Polynomial> {
    let mut shape = x.base.dims().to_vec();
    let mut unique = Vec::new();
    for &axis in axes {
        let d = x.base.normalize_axis(axis)?;
        shape[d] = 1;
        if !unique.contains(&(d as isize)) {
            unique.push(d as isize);
        }
    }
    if unique.is_empty() {
        return Ok(x.clone());
    }
    let p = x.base.broadcast_sub(&z.reshape(shape)?)?.exp()?;
    let mut mass = JetTerms::new();
    for (n, v) in exponential(x, p)?.terms {
        mass.insert(n, v.sum_dims(&unique, keep)?);
    }
    Ok(Polynomial {
        base: z.clone(),
        terms: log_mass(&mass)?,
        order: x.order,
    })
}
