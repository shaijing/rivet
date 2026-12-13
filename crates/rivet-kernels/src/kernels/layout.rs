use cuda_host::cuda_module;

#[cuda_module]
mod layout_kernels {
    use super::super::{View, position};
    use cuda_device::{kernel, ptx_asm, thread, uniform};

    #[kernel]
    pub unsafe fn ones_u8(out: *mut u8, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_u8(
        out: *mut u8,
        a: *const u8,
        _b: *const u8,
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ones_u32(out: *mut u32, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_u32(
        out: *mut u32,
        a: *const u32,
        _b: *const u32,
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ones_i16(out: *mut i16, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_i16(
        out: *mut i16,
        a: *const i16,
        _b: *const i16,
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ones_i32(out: *mut i32, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_i32(
        out: *mut i32,
        a: *const i32,
        _b: *const i32,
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ones_i64(out: *mut i64, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_i64(
        out: *mut i64,
        a: *const i64,
        _b: *const i64,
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ones_bf16(out: *mut u16, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 0x3f80;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_bf16(
        out: *mut u16,
        a: *const u16,
        _b: *const u16,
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ones_f16(out: *mut u16, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 0x3c00;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_f16(
        out: *mut u16,
        a: *const u16,
        _b: *const u16,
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ones_f32(out: *mut f32, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1.0;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_f32(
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn select_f32(
        out: *mut f32,
        a: *const f32,
        _b: *const f32,
        mask: *const u8,
        x: View,
        _y: View,
        m: View,
        n: u64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = if *mask.add(position(&m, i)) != 0 {
                    *a.add(position(&x, i))
                } else {
                    *_b.add(position(&_y, i))
                };
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn fold_f32(out: *mut f32, a: *const f32, x: View, y: View, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                let dst = out.add(position(&y, i)) as u64;
                let value = *a.add(position(&x, i));
                let _previous: f32;
                ptx_asm!("atom.add.f32 %0, [%1], %2;",
                    out("=f") _previous, in("l") dst, in("f") value, clobber("memory"));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn ones_f64(out: *mut f64, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = 1.0;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn copy_f64(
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
                *out.add(i as usize) = *a.add(position(&x, i));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn select_f64(
        out: *mut f64,
        a: *const f64,
        _b: *const f64,
        mask: *const u8,
        x: View,
        _y: View,
        m: View,
        n: u64,
    ) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = if *mask.add(position(&m, i)) != 0 {
                    *a.add(position(&x, i))
                } else {
                    *_b.add(position(&_y, i))
                };
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn fold_f64(out: *mut f64, a: *const f64, x: View, y: View, n: u64) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                let dst = out.add(position(&y, i)) as u64;
                let value = *a.add(position(&x, i));
                let _previous: f64;
                ptx_asm!("atom.add.f64 %0, [%1], %2;",
                    out("=d") _previous, in("l") dst, in("d") value, clobber("memory"));
                i += stride;
            }
        }
    }
}

pub use layout_kernels::*;
