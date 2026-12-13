//! Typed constant padding for strided views.

use cuda_host::cuda_module;

#[cuda_module]
mod padding_kernels {
    use super::super::View;
    use cuda_device::{device, kernel, thread, uniform};

    #[repr(C)]
    #[derive(Clone, Copy, cuda_core::DeviceCopy)]
    pub struct Padding {
        dims: [u64; 32],
        before: [u64; 32],
    }

    #[device]
    unsafe fn pad<T: Copy>(
        out: *mut T,
        input: *const T,
        x: View,
        padded: Padding,
        n: u64,
        fill: T,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            let mut linear = i;
            let mut offset = x.offset;
            let mut axis = x.rank as usize;
            let mut in_bounds = true;
            while axis != 0 {
                axis -= 1;
                // SAFETY: the host validates all axes and padded dimensions.
                let (dim, before, src_dim, src_stride) = unsafe {
                    (
                        *padded.dims.get_unchecked(axis),
                        *padded.before.get_unchecked(axis),
                        *x.dims.get_unchecked(axis),
                        *x.strides.get_unchecked(axis),
                    )
                };
                let coordinate = linear % dim;
                if coordinate < before || coordinate - before >= src_dim {
                    in_bounds = false;
                    break;
                }
                offset += (coordinate - before) * src_stride;
                linear /= dim;
            }
            // SAFETY: each in-bounds coordinate is part of the validated
            // source view. Each output element has one writer.
            unsafe {
                *out.add(i as usize) = if in_bounds {
                    *input.add(offset as usize)
                } else {
                    fill
                };
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn pad_constant_u8(
        out: *mut u8,
        input: *const u8,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, bits as u8) };
    }

    #[kernel]
    pub unsafe fn pad_constant_u32(
        out: *mut u32,
        input: *const u32,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, bits as u32) };
    }

    #[kernel]
    pub unsafe fn pad_constant_i16(
        out: *mut i16,
        input: *const i16,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, bits as i16) };
    }

    #[kernel]
    pub unsafe fn pad_constant_i32(
        out: *mut i32,
        input: *const i32,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, bits as i32) };
    }

    #[kernel]
    pub unsafe fn pad_constant_i64(
        out: *mut i64,
        input: *const i64,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, bits as i64) };
    }

    #[kernel]
    pub unsafe fn pad_constant_bf16(
        out: *mut u16,
        input: *const u16,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, bits as u16) };
    }

    #[kernel]
    pub unsafe fn pad_constant_f16(
        out: *mut u16,
        input: *const u16,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, bits as u16) };
    }

    #[kernel]
    pub unsafe fn pad_constant_f32(
        out: *mut f32,
        input: *const f32,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, f32::from_bits(bits as u32)) };
    }

    #[kernel]
    pub unsafe fn pad_constant_f64(
        out: *mut f64,
        input: *const f64,
        x: View,
        padded: Padding,
        n: u64,
        bits: u64,
    ) {
        unsafe { pad(out, input, x, padded, n, f64::from_bits(bits)) };
    }
}

pub use padding_kernels::*;
