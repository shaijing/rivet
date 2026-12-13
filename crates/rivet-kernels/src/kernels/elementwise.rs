use cuda_host::cuda_module;

#[cuda_module]
mod elementwise_kernels {
    use super::super::{View, position};
    use cuda_device::{device, kernel, thread, uniform};

    #[device]
    unsafe extern "C" {
        fn __nv_expf(x: f32) -> f32;
        fn __nv_exp(x: f64) -> f64;
        fn __nv_expm1f(x: f32) -> f32;
        fn __nv_expm1(x: f64) -> f64;
        fn __nv_logf(x: f32) -> f32;
        fn __nv_log(x: f64) -> f64;
        fn __nv_log1pf(x: f32) -> f32;
        fn __nv_log1p(x: f64) -> f64;
    }

    macro_rules! extreme {
        ($a:expr, $b:expr, $minimum:expr) => {{
            let a = $a;
            let b = $b;
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else if a == b {
                if a.is_sign_negative() == $minimum {
                    a
                } else {
                    b
                }
            } else if (a < b) == $minimum {
                a
            } else {
                b
            }
        }};
    }

    macro_rules! decimal_round {
        ($value:expr, $scale:expr, $decimals:expr) => {{
            let value = $value;
            let scale = $scale;
            if $decimals < 0.0 {
                (value / scale).round_ties_even() * scale
            } else if $decimals == 0.0 {
                value.round_ties_even()
            } else {
                let scaled = value * scale;
                if scaled.is_finite() {
                    scaled.round_ties_even() / scale
                } else {
                    value
                }
            }
        }};
    }

    #[kernel]
    pub unsafe fn add_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) + (*_b.add(position(&_y, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn add_scalar_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) + (_alpha as f32);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn sub_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) - (*_b.add(position(&_y, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn sub_scalar_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) - (_alpha as f32);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn mul_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) * (*_b.add(position(&_y, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn mul_scalar_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) * (_alpha as f32);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn div_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) / (*_b.add(position(&_y, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn div_scalar_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) / (_alpha as f32);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn minimum_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    extreme!(*a.add(position(&x, i)), *_b.add(position(&_y, i)), true);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn minimum_scalar_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = extreme!(*a.add(position(&x, i)), _alpha as f32, true);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn maximum_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    extreme!(*a.add(position(&x, i)), *_b.add(position(&_y, i)), false);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn maximum_scalar_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = extreme!(*a.add(position(&x, i)), _alpha as f32, false);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn affine_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) * (_alpha as f32) + (_beta as f32);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn neg_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = -(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn recip_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1.0 / (*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn rsqrt_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1.0 / (*a.add(position(&x, i))).sqrt();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn round_to_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    decimal_round!(*a.add(position(&x, i)), _alpha as f32, _beta);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn sign_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = {
                    let u = *a.add(position(&x, i));
                    if u == 0.0 || u.is_nan() {
                        u
                    } else {
                        1.0_f32.copysign(u)
                    }
                };
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn abs_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).abs();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn sqrt_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).sqrt();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn floor_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).floor();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ceil_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).ceil();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn trunc_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).trunc();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn exp_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = __nv_expf(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn expm1_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = __nv_expm1f(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn log_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = __nv_logf(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn log1p_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = __nv_log1pf(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn add_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) + (*_b.add(position(&_y, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn add_scalar_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) + (_alpha as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn sub_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) - (*_b.add(position(&_y, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn sub_scalar_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) - (_alpha as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn mul_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) * (*_b.add(position(&_y, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn mul_scalar_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) * (_alpha as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn div_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) / (*_b.add(position(&_y, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn div_scalar_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) / (_alpha as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn minimum_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    extreme!(*a.add(position(&x, i)), *_b.add(position(&_y, i)), true);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn minimum_scalar_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = extreme!(*a.add(position(&x, i)), _alpha as f64, true);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn maximum_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    extreme!(*a.add(position(&x, i)), *_b.add(position(&_y, i)), false);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn maximum_scalar_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = extreme!(*a.add(position(&x, i)), _alpha as f64, false);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn affine_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) * (_alpha as f64) + (_beta as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn neg_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = -(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn recip_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1.0 / (*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn rsqrt_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1.0 / (*a.add(position(&x, i))).sqrt();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn round_to_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    decimal_round!(*a.add(position(&x, i)), _alpha as f64, _beta);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn sign_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = {
                    let u = *a.add(position(&x, i));
                    if u == 0.0 || u.is_nan() {
                        u
                    } else {
                        1.0_f64.copysign(u)
                    }
                };
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn abs_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).abs();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn sqrt_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).sqrt();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn floor_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).floor();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ceil_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).ceil();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn trunc_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))).trunc();
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn exp_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = __nv_exp(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn expm1_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = __nv_expm1(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn log_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = __nv_log(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn log1p_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        x: View,
        _y: View,
        n: u64,
        _alpha: f64,
        _beta: f64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = __nv_log1p(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }
}

pub use elementwise_kernels::*;
