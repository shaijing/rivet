use cuda_host::cuda_module;

#[cuda_module]
mod comparison_kernels {
    use super::super::{View, position};
    use cuda_device::{kernel, thread, uniform};

    #[kernel]
    pub unsafe fn eq_f32(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) == (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn eq_scalar_f32(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) == (_alpha as f32)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ne_f32(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) != (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ne_scalar_f32(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) != (_alpha as f32)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn lt_f32(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) < (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn lt_scalar_f32(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) < (_alpha as f32)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn le_f32(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) <= (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn le_scalar_f32(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) <= (_alpha as f32)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn gt_f32(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) > (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn gt_scalar_f32(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) > (_alpha as f32)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ge_f32(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) >= (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ge_scalar_f32(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) >= (_alpha as f32)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cmp_equal_nan_f32(
        out: *mut u8,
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
                    let a = *a.add(position(&x, i));
                    let b = *_b.add(position(&_y, i));
                    (a == b || (a.is_nan() && b.is_nan())) as u8
                };
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn eq_f64(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) == (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn eq_scalar_f64(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) == (_alpha as f64)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ne_f64(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) != (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ne_scalar_f64(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) != (_alpha as f64)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn lt_f64(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) < (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn lt_scalar_f64(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) < (_alpha as f64)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn le_f64(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) <= (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn le_scalar_f64(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) <= (_alpha as f64)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn gt_f64(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) > (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn gt_scalar_f64(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) > (_alpha as f64)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ge_f64(
        out: *mut u8,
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
                    ((*a.add(position(&x, i))) >= (*_b.add(position(&_y, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ge_scalar_f64(
        out: *mut u8,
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
                *out.add(i as usize) = ((*a.add(position(&x, i))) >= (_alpha as f64)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cmp_equal_nan_f64(
        out: *mut u8,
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
                    let a = *a.add(position(&x, i));
                    let b = *_b.add(position(&_y, i));
                    (a == b || (a.is_nan() && b.is_nan())) as u8
                };
                i += stride;
            }
        }
    }
}

pub use comparison_kernels::*;
