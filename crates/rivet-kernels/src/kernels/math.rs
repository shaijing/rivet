//! Transcendental functions and activation kernels.

use cuda_host::cuda_module;

#[cuda_module]
mod math_kernels {
    use super::super::{
        View,
        device::{__nv_exp, __nv_expm1, __nv_log, __nv_log1p},
        position,
    };
    use cuda_device::{device, kernel, thread, uniform};

    #[device]
    unsafe extern "C" {
        fn __nv_jn(n: i32, x: f64) -> f64;
        fn __nv_yn(n: i32, x: f64) -> f64;
        fn __nv_erf(x: f64) -> f64;
        fn __nv_erfc(x: f64) -> f64;
        fn __nv_erfinv(x: f64) -> f64;
        fn __nv_tgamma(x: f64) -> f64;
        fn __nv_lgamma(x: f64) -> f64;
        fn __nv_pow(x: f64, y: f64) -> f64;
        fn __nv_atan2(x: f64, y: f64) -> f64;
        fn __nv_hypot(x: f64, y: f64) -> f64;
        fn __nv_fmod(x: f64, y: f64) -> f64;
        fn __nv_sin(x: f64) -> f64;
        fn __nv_cos(x: f64) -> f64;
        fn __nv_tan(x: f64) -> f64;
        fn __nv_asin(x: f64) -> f64;
        fn __nv_acos(x: f64) -> f64;
        fn __nv_atan(x: f64) -> f64;
        fn __nv_sinh(x: f64) -> f64;
        fn __nv_cosh(x: f64) -> f64;
        fn __nv_tanh(x: f64) -> f64;
        fn __nv_asinh(x: f64) -> f64;
        fn __nv_acosh(x: f64) -> f64;
        fn __nv_atanh(x: f64) -> f64;
    }

    use core::f64::consts::{FRAC_1_SQRT_2, PI};
    #[device]
    fn digamma(mut x: f64) -> f64 {
        if x == 0. {
            return -1. / x;
        }
        let mut shift = 0.;
        if x < 0. {
            let r = x - x.round();
            if r == 0. {
                return f64::NAN;
            }
            if r.abs() != 0.5 {
                shift = -PI / unsafe { __nv_tan(PI * r) };
            }
            x = 1. - x;
        }
        while x < 16. {
            shift -= 1. / x;
            x += 1.;
        }
        let z = (1. / x) * (1. / x);
        let series = 1. / 12.
            + z * (-1. / 120.
                + z * (1. / 252.
                    + z * (-1. / 240. + z * (1. / 132. + z * (-691. / 32760. + z / 12.)))));
        shift + (unsafe { __nv_log(x) } - 0.5 / x - z * series)
    }

    // Evaluate x^s * zeta(s,x) on x>0. Normalize by the first term so
    // higher orders do not form an overflowing factorial times a rounded zero.
    #[device]
    fn normalized_zeta(s: f64, x: f64) -> f64 {
        let mut sum = 0.;
        let mut offset = 0.;
        loop {
            let t = x + offset;
            let term = unsafe { __nv_exp(-s * __nv_log1p(offset / x)) };
            if term * (1. + t / (s - 1.)) <= f64::EPSILON * sum {
                break;
            }
            if t >= 16. && t >= 2.5 * s {
                let mut factor = s / t;
                let mut tail = t / (s - 1.) + 0.5;
                let mut i = 0;
                while i < 8 {
                    let c = match i {
                        0 => 1. / 12.,
                        1 => -1. / 720.,
                        2 => 1. / 30240.,
                        3 => -1. / 1209600.,
                        4 => 1. / 47900160.,
                        5 => -691. / 1307674368000.,
                        6 => 1. / 74724249600.,
                        _ => -3617. / 10670622842880000.,
                    };
                    tail += factor * c;
                    let j = (2 * i + 1) as f64;
                    factor *= (s + j) / t * ((s + j + 1.) / t);
                    i += 1;
                }
                sum += term * tail;
                break;
            }
            sum += term;
            offset += 1.;
        }
        sum
    }

    #[device]
    fn positive_polygamma(n: u32, x: f64) -> f64 {
        let s = f64::from(n) + 1.;
        let sum = normalized_zeta(s, x);
        let power = unsafe { __nv_pow(x, s) };
        let numerator = sum * unsafe { __nv_tgamma(s) };
        let magnitude =
            if (power.abs() >= f64::MIN_POSITIVE && power.is_finite()) && numerator.is_finite() {
                numerator / power
            } else {
                unsafe { __nv_exp(__nv_lgamma(s) + __nv_log(sum) - s * __nv_log(x)) }
            };
        if n % 2 == 0 { -magnitude } else { magnitude }
    }

    #[device]
    fn polygamma(n: u32, x: f64) -> f64 {
        if x.is_nan() || x == f64::NEG_INFINITY {
            return f64::NAN;
        }
        let even = n % 2 == 0;
        if x == f64::INFINITY {
            return if even { -0. } else { 0. };
        }
        if x > 0. {
            return positive_polygamma(n, x);
        }
        let fraction = (-x) - (-x).trunc();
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
    #[device]
    fn normal_tail_series(x: f64) -> (f64, f64) {
        let r = -(1. / x) * (1. / x);
        let mut sum = 1.;
        let mut term = 1.;
        let mut i = 0;
        while i < 48 {
            i += 1;
            term *= (2 * i + 1) as f64 * r;
            sum += term;
            if term.abs() < f64::EPSILON {
                break;
            }
        }
        (1. + r * sum, sum)
    }

    #[device]
    fn log_ndtr(x: f64) -> f64 {
        unsafe {
            if x < -10. {
                -0.5 * x * x - LOG_SQRT_TWO_PI - __nv_log(-x) + __nv_log(normal_tail_series(x).0)
            } else if x > 0. {
                __nv_log1p(-0.5 * __nv_erfc(x * FRAC_1_SQRT_2))
            } else {
                __nv_log(0.5 * __nv_erfc(-x * FRAC_1_SQRT_2))
            }
        }
    }

    #[device]
    fn safe(v: f64) -> f64 {
        if v.abs() < 1e-300 {
            1e-300f64.copysign(v)
        } else {
            v
        }
    }

    #[device]
    fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
        let mut c = 1.;
        let mut d = 1. / safe(1. - (a + b) / (a + 1.) * x);
        let mut value = d;
        let mut m = 1;
        while m <= 10000 {
            let k = m as f64;
            let t = a + 2. * k;
            let even = (k / t) * ((b - k) / (t - 1.)) * x;
            let odd = -((a + k) / t) * ((a + b + k) / (t + 1.)) * x;
            c = safe(1. + even / c);
            d = 1. / safe(1. + even * d);
            let mut update = c * d;
            c = safe(1. + odd / c);
            d = 1. / safe(1. + odd * d);
            update *= c * d;
            value *= update;
            if (update - 1.).abs() <= 4. * f64::EPSILON {
                return value;
            }
            m += 1;
        }
        f64::NAN
    }

    #[device]
    fn beta_value(a: f64, b: f64, x: f64, density: bool) -> f64 {
        if x < 0. || x > 1. || x.is_nan() {
            return f64::NAN;
        }
        unsafe {
            let norm = __nv_lgamma(a) + __nv_lgamma(b) - __nv_lgamma(a + b);
            if density {
                let mut log_pdf = -norm;
                if a != 1. {
                    log_pdf += (a - 1.) * __nv_log(x);
                }
                if b != 1. {
                    log_pdf += (b - 1.) * __nv_log1p(-x);
                }
                return __nv_exp(log_pdf);
            }
            if x == 0. || x == 1. {
                return x;
            }
            if a == 1. {
                return -__nv_expm1(b * __nv_log1p(-x));
            }
            if b == 1. {
                return __nv_pow(x, a);
            }
            let scale = a * __nv_log(x) + b * __nv_log1p(-x) - norm;
            if x < (a + 1.) / (a + b + 2.) {
                __nv_exp(scale + __nv_log(beta_fraction(a, b, x)) - __nv_log(a))
            } else {
                -__nv_expm1(scale + __nv_log(beta_fraction(b, a, 1. - x)) - __nv_log(b))
            }
        }
    }

    #[device]
    fn zeta(x: f64, s: f64) -> f64 {
        if x == 0. {
            return f64::INFINITY;
        }
        if x == f64::INFINITY {
            return 0.;
        }
        if x < 0. || x.is_nan() {
            return f64::NAN;
        }
        let sum = normalized_zeta(s, x);
        unsafe {
            let power = __nv_pow(x, s);
            if power >= f64::MIN_POSITIVE && power.is_finite() {
                sum / power
            } else {
                __nv_exp(__nv_log(sum) - s * __nv_log(x))
            }
        }
    }
    #[device]
    unsafe fn sigmoid(x: f64) -> f64 {
        unsafe {
            if x >= 0. {
                1. / (1. + __nv_exp(-x))
            } else {
                let z = __nv_exp(x);
                z / (1. + z)
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Op {
        Erf,
        Erfc,
        Erfinv,
        Gamma,
        Lgamma,
        Gelu,
        GeluErf,
        Elu,
        Powf,

        Sin,
        Cos,
        Tan,
        Asin,
        Acos,
        Atan,
        Sinh,
        Cosh,
        Tanh,
        Asinh,
        Acosh,
        Atanh,
        Sigmoid,
        Relu,
        LeakyRelu,
        Softplus,
        Silu,
        Deg2rad,
        Rad2deg,
    }

    #[device]
    unsafe fn apply(op: Op, x: f64, alpha: f64) -> f64 {
        unsafe {
            match op {
                Op::Erf => __nv_erf(x),
                Op::Erfc => __nv_erfc(x),
                Op::Erfinv => __nv_erfinv(x),
                Op::Gamma => __nv_tgamma(x),
                Op::Lgamma => __nv_lgamma(x),
                Op::Gelu => {
                    if x == f64::NEG_INFINITY {
                        -0.
                    } else {
                        0.5 * x * (1. + __nv_tanh(0.7978845608028654 * x * (1. + 0.044715 * x * x)))
                    }
                }
                Op::GeluErf => {
                    if x == f64::NEG_INFINITY {
                        -0.
                    } else {
                        0.5 * x * __nv_erfc(-x * core::f64::consts::FRAC_1_SQRT_2)
                    }
                }
                Op::Elu => {
                    if x > 0. {
                        x
                    } else {
                        alpha * __nv_expm1(x)
                    }
                }
                Op::Powf => __nv_pow(x, alpha),

                Op::Sin => __nv_sin(x),
                Op::Cos => __nv_cos(x),
                Op::Tan => __nv_tan(x),
                Op::Asin => __nv_asin(x),
                Op::Acos => __nv_acos(x),
                Op::Atan => __nv_atan(x),
                Op::Sinh => __nv_sinh(x),
                Op::Cosh => __nv_cosh(x),
                Op::Tanh => __nv_tanh(x),
                Op::Asinh => __nv_asinh(x),
                Op::Acosh => __nv_acosh(x),
                Op::Atanh => __nv_atanh(x),
                Op::Sigmoid => sigmoid(x),
                Op::Relu => {
                    if x < 0. {
                        0.
                    } else {
                        x
                    }
                }
                Op::LeakyRelu => {
                    if x < 0. {
                        if alpha == 0. { 0. } else { x * alpha }
                    } else {
                        x
                    }
                }
                Op::Softplus => x.max(0.) + __nv_log1p(__nv_exp(-x.abs())),
                Op::Silu => {
                    if x == f64::NEG_INFINITY {
                        -0.
                    } else {
                        x * sigmoid(x)
                    }
                }
                Op::Deg2rad => x * (core::f64::consts::PI / 180.),
                Op::Rad2deg => x * (180. / core::f64::consts::PI),
            }
        }
    }

    #[device]
    unsafe fn map_f32(out: *mut f32, input: *const f32, x: View, n: u64, alpha: f64, op: Op) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            // SAFETY: the host validates the input view and output length.
            unsafe {
                *out.add(i as usize) = apply(op, *input.add(position(&x, i)) as f64, alpha) as f32
            };
            i += stride;
        }
    }

    #[device]
    unsafe fn map_f64(out: *mut f64, input: *const f64, x: View, n: u64, alpha: f64, op: Op) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            // SAFETY: the host validates the input view and output length.
            unsafe {
                *out.add(i as usize) = apply(op, *input.add(position(&x, i)) as f64, alpha) as f64
            };
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn sin_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Sin) };
    }

    #[kernel]
    pub unsafe fn cos_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Cos) };
    }

    #[kernel]
    pub unsafe fn tan_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Tan) };
    }

    #[kernel]
    pub unsafe fn asin_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Asin) };
    }

    #[kernel]
    pub unsafe fn acos_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Acos) };
    }

    #[kernel]
    pub unsafe fn atan_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Atan) };
    }

    #[kernel]
    pub unsafe fn sinh_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Sinh) };
    }

    #[kernel]
    pub unsafe fn cosh_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Cosh) };
    }

    #[kernel]
    pub unsafe fn tanh_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Tanh) };
    }

    #[kernel]
    pub unsafe fn asinh_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Asinh) };
    }

    #[kernel]
    pub unsafe fn acosh_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Acosh) };
    }

    #[kernel]
    pub unsafe fn atanh_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Atanh) };
    }

    #[kernel]
    pub unsafe fn sigmoid_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Sigmoid) };
    }

    #[kernel]
    pub unsafe fn relu_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Relu) };
    }

    #[kernel]
    pub unsafe fn leaky_relu_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::LeakyRelu) };
    }

    #[kernel]
    pub unsafe fn softplus_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Softplus) };
    }

    #[kernel]
    pub unsafe fn silu_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Silu) };
    }

    #[kernel]
    pub unsafe fn deg2rad_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Deg2rad) };
    }

    #[kernel]
    pub unsafe fn rad2deg_f32(
        out: *mut f32,
        input: *const f32,
        _rhs: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, input, x, n, alpha, Op::Rad2deg) };
    }

    #[kernel]
    pub unsafe fn sin_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Sin) };
    }

    #[kernel]
    pub unsafe fn cos_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Cos) };
    }

    #[kernel]
    pub unsafe fn tan_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Tan) };
    }

    #[kernel]
    pub unsafe fn asin_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Asin) };
    }

    #[kernel]
    pub unsafe fn acos_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Acos) };
    }

    #[kernel]
    pub unsafe fn atan_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Atan) };
    }

    #[kernel]
    pub unsafe fn sinh_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Sinh) };
    }

    #[kernel]
    pub unsafe fn cosh_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Cosh) };
    }

    #[kernel]
    pub unsafe fn tanh_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Tanh) };
    }

    #[kernel]
    pub unsafe fn asinh_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Asinh) };
    }

    #[kernel]
    pub unsafe fn acosh_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Acosh) };
    }

    #[kernel]
    pub unsafe fn atanh_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Atanh) };
    }

    #[kernel]
    pub unsafe fn sigmoid_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Sigmoid) };
    }

    #[kernel]
    pub unsafe fn relu_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Relu) };
    }

    #[kernel]
    pub unsafe fn leaky_relu_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::LeakyRelu) };
    }

    #[kernel]
    pub unsafe fn softplus_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Softplus) };
    }

    #[kernel]
    pub unsafe fn silu_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Silu) };
    }

    #[kernel]
    pub unsafe fn deg2rad_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Deg2rad) };
    }

    #[kernel]
    pub unsafe fn rad2deg_f64(
        out: *mut f64,
        input: *const f64,
        _rhs: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, input, x, n, alpha, Op::Rad2deg) };
    }
    #[device]
    unsafe fn floor_pair(x: f64, y: f64, quotient: bool) -> f64 {
        let r = unsafe { __nv_fmod(x, y) };
        let adjust = r != 0. && r.is_sign_negative() != y.is_sign_negative();
        if quotient {
            if y == 0. {
                return x / y;
            }
            let q = (x - r) / y - if adjust { 1. } else { 0. };
            if q == 0. {
                0f64.copysign(x / y)
            } else {
                q.round()
            }
        } else if r == 0. {
            0f64.copysign(y)
        } else if adjust {
            r + y
        } else {
            r
        }
    }

    #[kernel]
    pub unsafe fn erf_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::Erf) };
    }

    #[kernel]
    pub unsafe fn erfc_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::Erfc) };
    }

    #[kernel]
    pub unsafe fn erfinv_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::Erfinv) };
    }

    #[kernel]
    pub unsafe fn gamma_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::Gamma) };
    }

    #[kernel]
    pub unsafe fn lgamma_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::Lgamma) };
    }

    #[kernel]
    pub unsafe fn gelu_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::Gelu) };
    }

    #[kernel]
    pub unsafe fn gelu_erf_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::GeluErf) };
    }

    #[kernel]
    pub unsafe fn elu_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::Elu) };
    }

    #[kernel]
    pub unsafe fn powf_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f32(out, a, x, n, alpha, Op::Powf) };
    }

    #[kernel]
    pub unsafe fn pow_f32(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = __nv_pow(u, v) as f32;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn atan2_f32(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = __nv_atan2(u, v) as f32;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn hypot_f32(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = __nv_hypot(u, v) as f32;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn fmod_f32(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = __nv_fmod(u, v) as f32;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn remainder_f32(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = floor_pair(u, v, false) as f32;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn floor_divide_f32(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = floor_pair(u, v, true) as f32;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn erf_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::Erf) };
    }

    #[kernel]
    pub unsafe fn erfc_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::Erfc) };
    }

    #[kernel]
    pub unsafe fn erfinv_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::Erfinv) };
    }

    #[kernel]
    pub unsafe fn gamma_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::Gamma) };
    }

    #[kernel]
    pub unsafe fn lgamma_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::Lgamma) };
    }

    #[kernel]
    pub unsafe fn gelu_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::Gelu) };
    }

    #[kernel]
    pub unsafe fn gelu_erf_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::GeluErf) };
    }

    #[kernel]
    pub unsafe fn elu_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::Elu) };
    }

    #[kernel]
    pub unsafe fn powf_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        unsafe { map_f64(out, a, x, n, alpha, Op::Powf) };
    }

    #[kernel]
    pub unsafe fn pow_f64(
        out: *mut f64,
        a: *const f64,
        b: *const f64,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = __nv_pow(u, v) as f64;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn atan2_f64(
        out: *mut f64,
        a: *const f64,
        b: *const f64,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = __nv_atan2(u, v) as f64;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn hypot_f64(
        out: *mut f64,
        a: *const f64,
        b: *const f64,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = __nv_hypot(u, v) as f64;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn fmod_f64(
        out: *mut f64,
        a: *const f64,
        b: *const f64,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = __nv_fmod(u, v) as f64;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn remainder_f64(
        out: *mut f64,
        a: *const f64,
        b: *const f64,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = floor_pair(u, v, false) as f64;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn floor_divide_f64(
        out: *mut f64,
        a: *const f64,
        b: *const f64,
        x: View,
        y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let u = *a.add(position(&x, i)) as f64;
                let v = *b.add(position(&y, i)) as f64;
                *out.add(i as usize) = floor_pair(u, v, true) as f64;
            }
            i += stride;
        }
    }
    #[kernel]
    pub unsafe fn digamma_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (digamma(x)) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn polygamma_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (if alpha == 0. {
                    digamma(x)
                } else {
                    polygamma(alpha as u32, x)
                }) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn log_ndtr_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (log_ndtr(x)) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn positive_lgamma_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (if x > 0. && x.is_finite() {
                    __nv_lgamma(x)
                } else {
                    f64::NAN
                }) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn bessel_jn_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (__nv_jn(alpha as i32, x)) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn bessel_yn_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (__nv_yn(alpha as i32, x)) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn zeta_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (zeta(x, alpha)) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn betainc_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (beta_value(alpha, beta, x, false)) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn beta_density_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (beta_value(alpha, beta, x, true)) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn log_ndtr_slope_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (if x < -10. {
                    -x / normal_tail_series(x).0
                } else {
                    __nv_exp(-0.5 * x * x - LOG_SQRT_TWO_PI - log_ndtr(x))
                }) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn log_ndtr_remainder_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (if x < -10. {
                    let t = normal_tail_series(x);
                    -t.1 / x / t.0
                } else {
                    x + __nv_exp(-0.5 * x * x - LOG_SQRT_TWO_PI - log_ndtr(x))
                }) as f32;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn digamma_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (digamma(x)) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn polygamma_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (if alpha == 0. {
                    digamma(x)
                } else {
                    polygamma(alpha as u32, x)
                }) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn log_ndtr_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (log_ndtr(x)) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn positive_lgamma_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (if x > 0. && x.is_finite() {
                    __nv_lgamma(x)
                } else {
                    f64::NAN
                }) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn bessel_jn_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (__nv_jn(alpha as i32, x)) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn bessel_yn_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (__nv_yn(alpha as i32, x)) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn zeta_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (zeta(x, alpha)) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn betainc_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (beta_value(alpha, beta, x, false)) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn beta_density_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        alpha: f64,
        beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (beta_value(alpha, beta, x, true)) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn log_ndtr_slope_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (if x < -10. {
                    -x / normal_tail_series(x).0
                } else {
                    __nv_exp(-0.5 * x * x - LOG_SQRT_TWO_PI - log_ndtr(x))
                }) as f64;
            }
            i += step;
        }
    }

    #[kernel]
    pub unsafe fn log_ndtr_remainder_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        view: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let step = u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            unsafe {
                let x = *a.add(position(&view, i)) as f64;
                *out.add(i as usize) = (if x < -10. {
                    let t = normal_tail_series(x);
                    -t.1 / x / t.0
                } else {
                    x + __nv_exp(-0.5 * x * x - LOG_SQRT_TWO_PI - log_ndtr(x))
                }) as f64;
            }
            i += step;
        }
    }
}

pub use math_kernels::*;
