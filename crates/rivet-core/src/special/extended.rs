//! Real-valued special functions with static parameters. Validated
//! floating attributes use exact bit patterns as SSA specialization keys.
use super::Special;
use crate::{DType, Error, Result, Tensor};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BetaShape(u64, u64);

impl BetaShape {
    pub fn parameters(self) -> (f64, f64) {
        (f64::from_bits(self.0), f64::from_bits(self.1))
    }

    #[cfg(feature = "autograd")]
    pub(crate) fn lower(self, first: bool) -> Option<Self> {
        let (a, b) = self.parameters();
        if first {
            (a > 1.).then(|| Self((a - 1.).to_bits(), self.1))
        } else {
            (b > 1.).then(|| Self(self.0, (b - 1.).to_bits()))
        }
    }

    fn log_beta(self) -> f64 {
        let (a, b) = self.parameters();
        libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b)
    }

    pub(super) fn density(self, x: f64) -> f64 {
        if !(0.0..=1.0).contains(&x) {
            return f64::NAN;
        }
        let (a, b) = self.parameters();
        let mut log_pdf = -self.log_beta();
        if a != 1. {
            log_pdf += (a - 1.) * x.ln();
        }
        if b != 1. {
            log_pdf += (b - 1.) * (-x).ln_1p();
        }
        log_pdf.exp()
    }

    pub(super) fn regularized(self, x: f64) -> f64 {
        if !(0.0..=1.0).contains(&x) {
            return f64::NAN;
        }
        if x == 0. || x == 1. {
            return x;
        }
        let (a, b) = self.parameters();
        if a == 1. {
            return -(b * (-x).ln_1p()).exp_m1();
        }
        if b == 1. {
            return x.powf(a);
        }
        // Evaluate the nearer tail. The smaller argument keeps the
        // continued fraction away from its slow convergence at one.
        let left = x < (a + 1.) / (a + b + 2.);
        let (p, q, u) = if left { (a, b, x) } else { (b, a, 1. - x) };
        let log_scale = a * x.ln() + b * (-x).ln_1p() - self.log_beta();
        let log_tail = log_scale + beta_fraction(p, q, u).ln() - p.ln();
        if left {
            log_tail.exp()
        } else {
            -log_tail.exp_m1()
        }
    }
}

// Modified Lentz evaluation of the incomplete-beta continued fraction.
// Alternate the even and odd coefficients before testing convergence.
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let safe = |v: f64| {
        if v.abs() < 1e-300 {
            1e-300f64.copysign(v)
        } else {
            v
        }
    };
    let mut c = 1.;
    let mut d = safe(1. - (a + b) / (a + 1.) * x).recip();
    let mut value = d;
    for m in 1..=10_000 {
        let k = f64::from(m);
        let t = a + 2. * k;
        let even = (k / t) * ((b - k) / (t - 1.)) * x;
        let odd = -((a + k) / t) * ((a + b + k) / (t + 1.)) * x;
        let mut update = 1.;
        for coeff in [even, odd] {
            c = safe(1. + coeff / c);
            d = safe(1. + coeff * d).recip();
            update *= c * d;
        }
        value *= update;
        if (update - 1.).abs() <= 4. * f64::EPSILON {
            return value;
        }
    }
    f64::NAN
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ZetaExponent(u64);

impl ZetaExponent {
    pub fn value(self) -> f64 {
        f64::from_bits(self.0)
    }

    pub(super) fn hurwitz(self, q: f64) -> f64 {
        if q == 0. {
            return f64::INFINITY;
        }
        if q == f64::INFINITY {
            return 0.;
        }
        if q.is_nan() || q < 0. {
            return f64::NAN;
        }
        let s = self.value();
        let sum = super::normalized_zeta(s, q);
        let scale = q.powf(s);
        if scale.is_normal() {
            sum / scale
        } else {
            (sum.ln() - s * q.ln()).exp()
        }
    }
}

impl Special {
    /// Regularized incomplete beta I_x(a,b) for static finite positive shapes.
    pub fn betainc(a: f64, b: f64) -> Result<Self> {
        if !(a > 0. && b > 0. && (a + b).is_finite()) {
            return Err(Error::InvalidArgument {
                op: "betainc",
                reason: "expected positive static shapes with a finite sum",
            });
        }
        Ok(Self::Betainc(BetaShape(a.to_bits(), b.to_bits())))
    }

    /// Hurwitz zeta ζ(s,q) as a function of q with finite static s > 1.
    pub fn zeta(s: f64) -> Result<Self> {
        if !s.is_finite() || s <= 1. {
            return Err(Error::InvalidArgument {
                op: "zeta",
                reason: "expected a finite static exponent greater than one",
            });
        }
        Ok(Self::Zeta(ZetaExponent(s.to_bits())))
    }
}

// The ordinary beta function is differentiable in both broadcast operands.
// Promote the log-gamma difference before subtraction for f32 inputs.
macro_rules! beta {
    ($x:expr, $y:expr, $dx:expr, $dy:expr, $add:ident, $sub:ident) => {{
        let (dx, dy) = ($dx, $dy);
        if dx != dy {
            return Err(Error::DTypeMismatch { lhs: dx, rhs: dy });
        }
        if !matches!(dx, DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "beta",
                dtype: dx,
            });
        }
        let x = $x.to_dtype(DType::F64)?;
        let y = $y.to_dtype(DType::F64)?;
        let a = x.special(Special::PositiveLgamma)?;
        let b = y.special(Special::PositiveLgamma)?;
        let denominator = x.$add(&y)?.special(Special::PositiveLgamma)?;
        a.$add(&b)?.$sub(&denominator)?.exp()?.to_dtype(dx)
    }};
}
impl Tensor {
    /// Euler beta B(x,y) for positive finite real inputs. Both arguments
    /// are differentiable and may broadcast. Invalid entries return NaN.
    pub fn beta(&self, other: &Self) -> Result<Self> {
        beta!(
            self,
            other,
            self.dtype(),
            other.dtype(),
            broadcast_add,
            broadcast_sub
        )
    }

    /// I_x(a,b) on [0,1]. Only the tensor x is differentiated.
    pub fn betainc(&self, a: f64, b: f64) -> Result<Self> {
        self.special(Special::betainc(a, b)?)
    }
    /// Hurwitz zeta ζ(s,q) with q=self>0 and constant s>1.
    pub fn zeta(&self, s: f64) -> Result<Self> {
        self.special(Special::zeta(s)?)
    }
    /// Bessel J of a nonnegative integer order.
    pub fn bessel_jn(&self, order: u16) -> Result<Self> {
        self.special(Special::BesselJn(order))
    }
    /// Bessel Y of a nonnegative integer order, for positive real arguments.
    pub fn bessel_yn(&self, order: u16) -> Result<Self> {
        self.special(Special::BesselYn(order))
    }
}
#[cfg(feature = "autograd")]
impl crate::autograd::Expr {
    /// Euler beta B(x,y) for positive finite real inputs. Both arguments
    /// are differentiable and may broadcast. Invalid entries return NaN.
    pub fn beta(&self, other: &Self) -> Result<Self> {
        beta!(self, other, self.spec().dtype, other.spec().dtype, add, sub)
    }

    /// I_x(a,b) on [0,1]. Only the tensor x is differentiated.
    pub fn betainc(&self, a: f64, b: f64) -> Result<Self> {
        self.special(Special::betainc(a, b)?)
    }
    /// Hurwitz zeta ζ(s,q) with q=self>0 and constant s>1.
    pub fn zeta(&self, s: f64) -> Result<Self> {
        self.special(Special::zeta(s)?)
    }
    /// Bessel J of a nonnegative integer order.
    pub fn bessel_jn(&self, order: u16) -> Result<Self> {
        self.special(Special::BesselJn(order))
    }
    /// Bessel Y of a nonnegative integer order, for positive real arguments.
    pub fn bessel_yn(&self, order: u16) -> Result<Self> {
        self.special(Special::BesselYn(order))
    }
}
