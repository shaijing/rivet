//! Scalar special functions evaluated in f64 before storage rounding.
mod extended;
use crate::{Result, Tensor};
use extended::{BetaShape, ZetaExponent};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, PI};

/// Elementwise real special functions. Polygamma's order is static and
/// its order-zero case is identical to digamma.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Special {
    Erf,
    Erfc,
    Erfinv,
    Gamma,
    /// Logarithm of the absolute value of gamma.
    Lgamma,
    Digamma,
    Polygamma(u32),
    /// Logarithm of the standard normal cumulative distribution function.
    LogNdtr,
    /// Regularized incomplete beta with fixed positive parameters.
    Betainc(BetaShape),
    /// Hurwitz zeta with a fixed real exponent greater than one.
    Zeta(ZetaExponent),
    BesselJn(u16),
    BesselYn(u16),
    #[doc(hidden)]
    PositiveLgamma,
    #[doc(hidden)]
    BetaDensity(BetaShape),
    /// Standard normal density divided by its cumulative probability.
    #[doc(hidden)]
    LogNdtrSlope,
    /// x plus the standard normal inverse Mills ratio, evaluated without
    /// cancellation in the negative tail.
    #[doc(hidden)]
    LogNdtrRemainder,
}

// Keep public names, the attribute-free constructor and the staged
// catalogue exhaustive over the same set of functions.
macro_rules! special_names {
    ($($unit:ident => $name:literal,)+ ; $($param:ident => $attr:literal,)+) => {
        impl Special {
            pub(crate) const NAMES: &'static [&'static str] = &[$($name,)+ $($attr,)+];
            pub fn name(self) -> &'static str {
                match self { $(Self::$unit => $name,)+ $(Self::$param(_) => $attr,)+ }
            }
            pub(crate) fn from_name(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$unit),)+ _ => None }
            }
        }
    };
}

special_names! {
    Erf => "erf",
    Erfc => "erfc",
    Erfinv => "erfinv",
    Gamma => "gamma",
    Lgamma => "lgamma",
    Digamma => "digamma",
    LogNdtr => "log_ndtr",
    PositiveLgamma => "positive_lgamma",
    LogNdtrSlope => "log_ndtr_slope",
    LogNdtrRemainder => "log_ndtr_remainder",
    ;
    Polygamma => "polygamma",
    Betainc => "betainc",
    Zeta => "zeta",
    BesselJn => "bessel_jn",
    BesselYn => "bessel_yn",
    BetaDensity => "beta_density",
}

impl Special {
    pub(crate) fn evaluate(self, x: f64) -> f64 {
        match self {
            Self::Erf => libm::erf(x),
            Self::Erfc => libm::erfc(x),
            Self::Erfinv => erfinv(x),
            Self::Gamma => libm::tgamma(x),
            Self::Lgamma => libm::lgamma(x),
            Self::Digamma | Self::Polygamma(0) => digamma(x),
            Self::Polygamma(order) => polygamma(order, x),
            Self::LogNdtr => log_ndtr(x),
            Self::Betainc(shape) => shape.regularized(x),
            Self::Zeta(s) => s.hurwitz(x),
            Self::BesselJn(n) => libm::jn(i32::from(n), x),
            Self::BesselYn(n) => libm::yn(i32::from(n), x),
            Self::PositiveLgamma if x > 0. && x.is_finite() => libm::lgamma(x),
            Self::PositiveLgamma => f64::NAN,
            Self::BetaDensity(shape) => shape.density(x),
            Self::LogNdtrSlope if x < -10. => -x / normal_tail_series(x).0,
            Self::LogNdtrRemainder if x < -10. => {
                let (series, rest) = normal_tail_series(x);
                -x.recip() * rest / series
            }
            Self::LogNdtrRemainder => x + Self::LogNdtrSlope.evaluate(x),
            Self::LogNdtrSlope => (-0.5 * x * x - LOG_SQRT_TWO_PI - log_ndtr(x)).exp(),
        }
    }
}

// Solve erf(y) = p for positive y using Halley's method. Near 1 the
// complementary residual keeps all the information in the last input ulp.
fn erfinv(x: f64) -> f64 {
    let p = x.abs();
    if p > 1. || p.is_nan() {
        return f64::NAN;
    }
    if p == 1. {
        return f64::INFINITY.copysign(x);
    }
    if p == 0. {
        return x;
    }
    let tail = p > 0.75;
    let mut y = if tail {
        let t = (-(-p).ln_1p()).sqrt();
        t - (t.ln() + 0.5 * PI.ln()) / (2. * t)
    } else {
        p / FRAC_2_SQRT_PI
    };
    for _ in 0..6 {
        let residual = if tail {
            (1. - p) - libm::erfc(y)
        } else {
            libm::erf(y) - p
        };
        let correction = residual / (FRAC_2_SQRT_PI * (-y * y).exp() + y * residual);
        y -= correction;
        if correction.abs() <= f64::EPSILON * y {
            break;
        }
    }
    y.copysign(x)
}

// Shift away from the pole before applying the differentiated Stirling
// expansion. Reflection uses the signed fractional part, not pi*x.
fn digamma(mut x: f64) -> f64 {
    if x == 0. {
        return -x.recip();
    }
    if x < 0. {
        let r = x - x.round();
        if r == 0. {
            return f64::NAN;
        }
        let reflection = if r.abs() == 0.5 {
            0.
        } else {
            PI / (PI * r).tan()
        };
        return digamma(1. - x) - reflection;
    }
    let mut shift = 0.;
    while x < 16. {
        shift -= x.recip();
        x += 1.;
    }
    let z = x.recip().powi(2);
    let terms = [
        1. / 12.,
        -1. / 120.,
        1. / 252.,
        -1. / 240.,
        1. / 132.,
        -691. / 32760.,
        1. / 12.,
    ];
    let series = terms.iter().rev().fold(0., |acc, &c| c + z * acc);
    shift + (x.ln() - 0.5 / x - z * series)
}

// Evaluate x^s * zeta(s,x) on x>0. Normalize by the first term so
// higher orders do not form an overflowing factorial times a rounded zero.
fn normalized_zeta(s: f64, x: f64) -> f64 {
    let mut sum = 0.;
    for k in 0.. {
        let offset = f64::from(k);
        let t = x + offset;
        let term = (-s * (offset / x).ln_1p()).exp();
        // Integral test bounds the whole remaining sum.
        if term * (1. + t / (s - 1.)) <= f64::EPSILON * sum {
            break;
        }
        if t >= 16. && t >= 2.5 * s {
            // Euler-Maclaurin tail. The coefficients are B_2j/(2j)!.
            const COEFFICIENTS: [f64; 8] = [
                1. / 12.,
                -1. / 720.,
                1. / 30240.,
                -1. / 1209600.,
                1. / 47900160.,
                -691. / 1307674368000.,
                1. / 74724249600.,
                -3617. / 10670622842880000.,
            ];
            let mut factor = s / t;
            let mut tail = t / (s - 1.) + 0.5;
            for (i, c) in COEFFICIENTS.iter().enumerate() {
                tail += factor * c;
                let j = (2 * i + 1) as f64;
                factor *= (s + j) / t * ((s + j + 1.) / t);
            }
            sum += term * tail;
            break;
        }
        sum += term;
    }
    sum
}

fn positive_polygamma(n: u32, x: f64) -> f64 {
    let s = f64::from(n) + 1.;
    let sum = normalized_zeta(s, x);
    let power = x.powf(s);
    let numerator = sum * libm::tgamma(s);
    let magnitude = if power.is_normal() && numerator.is_finite() {
        numerator / power
    } else {
        (libm::lgamma(s) + sum.ln() - s * x.ln()).exp()
    };
    if n.is_multiple_of(2) {
        -magnitude
    } else {
        magnitude
    }
}

fn polygamma(n: u32, x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    let even = n.is_multiple_of(2);
    if x == f64::INFINITY {
        return if even { -0. } else { 0. };
    }
    if x > 0. {
        return positive_polygamma(n, x);
    }
    let fraction = (-x).fract();
    if fraction == 0. {
        return if even {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    // Split the series at zero and reverse its finite negative prefix.
    // This avoids a number of recurrence steps proportional to |x|.
    let remainder = positive_polygamma(n, 1. - x);
    if even && fraction == 0.5 {
        return remainder;
    }
    let left = positive_polygamma(n, fraction);
    let right = positive_polygamma(n, 1. - fraction);
    if even {
        (right - left) + remainder
    } else {
        (left - remainder) + right
    }
}

const LOG_SQRT_TWO_PI: f64 = 0.9189385332046728;

// For x<-10, Phi(x) = phi(x)/(-x) * (1 - rest/x²). Keep the
// correction separate: when the series rounds to 1, x+phi/Phi still
// contributes an O(1) term to the curvature of log Phi.
fn normal_tail_series(x: f64) -> (f64, f64) {
    let r = -x.recip().powi(2);
    let mut sum = 1.;
    let mut term = 1.;
    for i in 1..=48 {
        term *= f64::from(2 * i + 1) * r;
        sum += term;
        if term.abs() < f64::EPSILON {
            break;
        }
    }
    (1. + r * sum, sum)
}

fn log_ndtr(x: f64) -> f64 {
    if x < -10. {
        -0.5 * x * x - LOG_SQRT_TWO_PI - (-x).ln() + normal_tail_series(x).0.ln()
    } else if x > 0. {
        (-0.5 * libm::erfc(x * FRAC_1_SQRT_2)).ln_1p()
    } else {
        (0.5 * libm::erfc(-x * FRAC_1_SQRT_2)).ln()
    }
}

impl Tensor {
    /// Gauss error function.
    pub fn erf(&self) -> Result<Self> {
        self.special(Special::Erf)
    }
    /// Complementary error function, including small positive tail probabilities.
    pub fn erfc(&self) -> Result<Self> {
        self.special(Special::Erfc)
    }
    /// Inverse error function. The endpoints ±1 give signed infinities and values outside [-1, 1] give NaN.
    pub fn erfinv(&self) -> Result<Self> {
        self.special(Special::Erfinv)
    }
    /// Real gamma function.
    pub fn gamma(&self) -> Result<Self> {
        self.special(Special::Gamma)
    }
    /// Logarithm of the absolute value of gamma.
    pub fn lgamma(&self) -> Result<Self> {
        self.special(Special::Lgamma)
    }
    /// Logarithmic derivative of gamma.
    pub fn digamma(&self) -> Result<Self> {
        self.special(Special::Digamma)
    }
    /// Derivative of order `order` of digamma. Order zero gives digamma itself.
    pub fn polygamma(&self, order: u32) -> Result<Self> {
        self.special(Special::Polygamma(order))
    }
    /// Logarithm of the standard normal cumulative distribution function.
    pub fn log_ndtr(&self) -> Result<Self> {
        self.special(Special::LogNdtr)
    }
}

impl crate::autograd::Expr {
    fn special(&self, function: Special) -> Result<Self> {
        self.bind(crate::autograd::Primitive::Special(function), &[self])
    }
    pub fn erf(&self) -> Result<Self> {
        self.special(Special::Erf)
    }
    pub fn erfc(&self) -> Result<Self> {
        self.special(Special::Erfc)
    }
    pub fn erfinv(&self) -> Result<Self> {
        self.special(Special::Erfinv)
    }
    pub fn gamma(&self) -> Result<Self> {
        self.special(Special::Gamma)
    }
    pub fn lgamma(&self) -> Result<Self> {
        self.special(Special::Lgamma)
    }
    pub fn digamma(&self) -> Result<Self> {
        self.special(Special::Digamma)
    }
    pub fn polygamma(&self, order: u32) -> Result<Self> {
        self.special(Special::Polygamma(order))
    }
    pub fn log_ndtr(&self) -> Result<Self> {
        self.special(Special::LogNdtr)
    }
}
