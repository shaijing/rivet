//! Masked selection for dense, broadcast and strided views.

use cuda_host::cuda_module;

#[cuda_module]
mod ternary_kernels {
    use super::super::View;
    use super::super::position;
    use cuda_device::{device, kernel, thread, uniform};

    #[device]
    unsafe fn select<T: Copy>(
        out: *mut T,
        yes: *const T,
        no: *const T,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            // SAFETY: the host checks each view against its allocation and
            // gives each thread disjoint output positions.
            unsafe {
                *out.add(i as usize) = if *mask.add(position(&m, i)) != 0 {
                    *yes.add(position(&x, i))
                } else {
                    *no.add(position(&y, i))
                };
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn select_u8(
        out: *mut u8,
        yes: *const u8,
        no: *const u8,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }

    #[kernel]
    pub unsafe fn select_u32(
        out: *mut u32,
        yes: *const u32,
        no: *const u32,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }

    #[kernel]
    pub unsafe fn select_i16(
        out: *mut i16,
        yes: *const i16,
        no: *const i16,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }

    #[kernel]
    pub unsafe fn select_i32(
        out: *mut i32,
        yes: *const i32,
        no: *const i32,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }

    #[kernel]
    pub unsafe fn select_i64(
        out: *mut i64,
        yes: *const i64,
        no: *const i64,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }

    #[kernel]
    pub unsafe fn select_bf16(
        out: *mut u16,
        yes: *const u16,
        no: *const u16,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }

    #[kernel]
    pub unsafe fn select_f16(
        out: *mut u16,
        yes: *const u16,
        no: *const u16,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }

    #[kernel]
    pub unsafe fn select_f32(
        out: *mut f32,
        yes: *const f32,
        no: *const f32,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }

    #[kernel]
    pub unsafe fn select_f64(
        out: *mut f64,
        yes: *const f64,
        no: *const f64,
        mask: *const u8,
        x: View,
        y: View,
        m: View,
        n: u64,
    ) {
        unsafe { select(out, yes, no, mask, x, y, m, n) };
    }
}

pub use ternary_kernels::*;
