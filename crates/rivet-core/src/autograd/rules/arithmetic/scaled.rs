//! Products with a wide exponent range. The common case is ordinary f64
//! arithmetic. Only redo a product if an intermediate left the normal range.

pub(in crate::autograd::rules) fn product<const N: usize, const M: usize>(
    factors: [f64; N],
    divisors: [f64; M],
) -> f64 {
    let mut value = 1.;
    for x in factors {
        value *= x;
        if !value.is_normal() {
            return scaled(factors, divisors);
        }
    }
    for x in divisors {
        value /= x;
        if !value.is_normal() {
            return scaled(factors, divisors);
        }
    }
    value
}

#[cold]
fn scaled<const N: usize, const M: usize>(factors: [f64; N], divisors: [f64; M]) -> f64 {
    let mut mantissa = 1.;
    let mut exponent = 0;
    for x in factors {
        let (m, e) = libm::frexp(x);
        mantissa *= m;
        exponent += e;
    }
    for x in divisors {
        let (m, e) = libm::frexp(x);
        mantissa /= m;
        exponent -= e;
    }
    libm::scalbn(mantissa, exponent)
}

fn power(x: f64, n: f64, shift: f64, factors: [f64; 4]) -> f64 {
    let exponent = n - shift;
    let [g, h, a, b] = factors;
    if !x.is_finite() || x == 0. || !n.is_finite() {
        // Subtracting one can round back to an even exponent. Preserve
        // the sign of the exact odd power at -0 and -infinity.
        let p = if x.is_sign_negative() && n.is_finite() && n.fract() == 0. {
            let magnitude = x.abs().powf(exponent);
            if (n % 2. != 0.) != (shift == 1.) {
                -magnitude
            } else {
                magnitude
            }
        } else {
            x.powf(exponent)
        };
        return product([p, g, h, a, b], []);
    }
    if x < 0. && n.fract() != 0. {
        // Even when n - 1 rounds to an integer, the forward is undefined.
        return f64::NAN;
    }
    // FastTwoSum recovers the rounding error in n - shift. Losing even
    // one low bit here is amplified by ln(x) for extreme x.
    let residual = if n.abs() >= shift {
        (n - exponent) - shift
    } else {
        n - (exponent + shift)
    };
    let sign = if x < 0. && ((n % 2. != 0.) != (shift == 1.)) {
        -1.
    } else {
        1.
    };
    let x = x.abs();
    let p = x.powf(exponent);
    if p.is_normal() && residual == 0. {
        return product([sign * p, g, h, a, b], []);
    }
    if p.is_normal() {
        return product([sign * x.powf(residual), p, g, h, a, b], []);
    }
    // Divide the exponent by a power of two, so an otherwise unrepresentable
    // power can still be combined with both seeds and the two coefficients.
    // Eight parts cover every recoverable product of these four f64 factors.
    // At very large n the entire shift may be in the residual.
    // Split it too, so a correction such as (1e-300)^(-2) stays finite.
    let r = x.powf(exponent * 0.125) * x.powf(residual * 0.125);
    scaled([sign, r, r, r, r, r, r, r, r, g, h, a, b], [])
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Partial {
    Base,
    Exponent,
    Denominator,
    BaseBase,
    BaseExponent,
    ExponentExponent,
    NumeratorDenominator,
    DenominatorDenominator,
}

impl Partial {
    pub(super) fn derivative(self, position: usize) -> Self {
        use Partial::*;
        match (self, position) {
            (Base, 0) => BaseBase,
            (Base, 1) | (Exponent, 0) => BaseExponent,
            (Exponent, 1) => ExponentExponent,
            (Denominator, 0) => NumeratorDenominator,
            (Denominator, 1) => DenominatorDenominator,
            (_, 2) => self, // derivative with respect to the inner seed
            _ => unreachable!("only first partials are recorded"),
        }
    }

    pub(super) fn evaluate(self, x: f64, y: f64, g: f64, h: f64) -> f64 {
        use Partial::*;
        match self {
            Denominator => product([-g, x, h], [y, y]),
            NumeratorDenominator => product([-g, h], [y, y]),
            DenominatorDenominator => product([2., g, x, h], [y, y, y]),
            Base | BaseBase if y == 0. => 0.,
            BaseBase if y == 1. => 0.,
            Base => power(x, y, 1., [g, h, y, 1.]),
            BaseBase => power(x, y, 2., [g, h, y, y - 1.]),
            Exponent | ExponentExponent if x == 0. && y > 0. => 0.,
            Exponent => power(x, y, 0., [g, h, x.ln(), 1.]),
            ExponentExponent => power(x, y, 0., [g, h, x.ln(), x.ln()]),
            BaseExponent if x == 0. && (y == 0. || y > 1.) => 0.,
            BaseExponent => power(x, y, 1., [g, h, y.mul_add(x.ln(), 1.), 1.]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Partial, product};

    #[test]
    fn scaled_products_keep_subnormals_and_signs() {
        let tiny = f64::from_bits(1);
        let max = f64::MAX;
        assert_eq!(product([max, max], [max, max]), 1.);
        assert_eq!(product([tiny, tiny], [tiny]), tiny);
        assert_eq!(product([-0., max], [-tiny]).to_bits(), 0);
        assert_eq!(product([-0., max], [tiny]).to_bits(), (-0f64).to_bits());
        assert!(product([0.], [0.]).is_nan());
    }

    #[test]
    fn shift_preserves_parity_beyond_f64_integer_precision() {
        let n = 2f64.powi(54);
        assert_eq!(Partial::Base.evaluate(-1., n, 1., 1.), -n);
        assert_eq!(Partial::BaseBase.evaluate(-1., n, 1., 1.), n * (n - 1.));
    }
}
