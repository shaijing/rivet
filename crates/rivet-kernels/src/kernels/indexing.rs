//! Index remapping for strided tensor views.

use cuda_host::cuda_module;

#[cuda_module]
mod indexing_kernels {
    use super::super::View;
    use cuda_device::{device, kernel, thread, uniform};

    #[device]
    unsafe fn flip<T: Copy>(out: *mut T, input: *const T, x: View, n: u64, reverse: u32) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            let mut linear = i;
            let mut offset = x.offset;
            let mut axis = x.rank as usize;
            while axis != 0 {
                axis -= 1;
                // SAFETY: the host validates the rank and all view coordinates.
                let dim = unsafe { *x.dims.get_unchecked(axis) };
                let coordinate = linear % dim;
                let coordinate = if reverse & (1 << axis) != 0 {
                    dim - 1 - coordinate
                } else {
                    coordinate
                };
                offset += coordinate * unsafe { *x.strides.get_unchecked(axis) };
                linear /= dim;
            }
            // SAFETY: reversal stays inside the validated input view and
            // every thread owns disjoint positions in the output.
            unsafe { *out.add(i as usize) = *input.add(offset as usize) };
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn flip_u8(out: *mut u8, input: *const u8, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }

    #[kernel]
    pub unsafe fn flip_u32(out: *mut u32, input: *const u32, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }

    #[kernel]
    pub unsafe fn flip_i16(out: *mut i16, input: *const i16, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }

    #[kernel]
    pub unsafe fn flip_i32(out: *mut i32, input: *const i32, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }

    #[kernel]
    pub unsafe fn flip_i64(out: *mut i64, input: *const i64, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }

    #[kernel]
    pub unsafe fn flip_bf16(out: *mut u16, input: *const u16, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }

    #[kernel]
    pub unsafe fn flip_f16(out: *mut u16, input: *const u16, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }

    #[kernel]
    pub unsafe fn flip_f32(out: *mut f32, input: *const f32, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }

    #[kernel]
    pub unsafe fn flip_f64(out: *mut f64, input: *const f64, x: View, n: u64, reverse: u32) {
        unsafe { flip(out, input, x, n, reverse) };
    }
}

pub use indexing_kernels::*;
