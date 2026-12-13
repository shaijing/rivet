//! Transcendental functions and activation kernels.

use cuda_host::cuda_module;

#[cuda_module]
mod math_kernels {
    use super::super::{
        View,
        device::{__nv_exp, __nv_log1p},
        position,
    };
    use cuda_device::{device, kernel, thread, uniform};

    #[device]
    unsafe extern "C" {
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
}

pub use math_kernels::*;
