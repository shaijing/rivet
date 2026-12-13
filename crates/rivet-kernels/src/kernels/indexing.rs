//! Index remapping for strided tensor views.

use cuda_host::cuda_module;

#[cuda_module]
mod indexing_kernels {
    use super::super::{View, position};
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
    #[device]
    unsafe fn copy_into<T: Copy>(out: *mut T, input: *const T, src: View, dest: View, n: u64) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < n {
            // SAFETY: both views are validated and the destination view is injective.
            unsafe { *out.add(position(&dest, i)) = *input.add(position(&src, i)) };
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn copy_into_u8(out: *mut u8, input: *const u8, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }

    #[kernel]
    pub unsafe fn copy_into_u32(out: *mut u32, input: *const u32, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }

    #[kernel]
    pub unsafe fn copy_into_i16(out: *mut i16, input: *const i16, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }

    #[kernel]
    pub unsafe fn copy_into_i32(out: *mut i32, input: *const i32, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }

    #[kernel]
    pub unsafe fn copy_into_i64(out: *mut i64, input: *const i64, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }

    #[kernel]
    pub unsafe fn copy_into_bf16(out: *mut u16, input: *const u16, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }

    #[kernel]
    pub unsafe fn copy_into_f16(out: *mut u16, input: *const u16, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }

    #[kernel]
    pub unsafe fn copy_into_f32(out: *mut f32, input: *const f32, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }

    #[kernel]
    pub unsafe fn copy_into_f64(out: *mut f64, input: *const f64, src: View, dest: View, n: u64) {
        unsafe { copy_into(out, input, src, dest, n) };
    }
    // One thread owns each lane. Processing updates in index order preserves
    // last-writer and repeated-add semantics without racing duplicate ids.
    #[device]
    unsafe fn indexed<T: Copy + core::ops::Add<Output = T>>(
        full: *mut T,
        selected: *mut T,
        ids: *const i64,
        invalid: *mut i64,
        layout: View,
        lanes: u64,
        width: u64,
        inner: u64,
        axis: u32,
        select: u32,
        mode: u32,
    ) {
        let mut lane = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while lane < lanes {
            let start = (lane / inner) * width * inner + lane % inner;
            let mut j = 0;
            while j < width {
                let slot = start + j * inner;
                unsafe {
                    let id = *ids.add(if select != 0 {
                        j as usize
                    } else {
                        slot as usize
                    });
                    if id < 0 || id as u64 >= layout.dims[axis as usize] {
                        let previous: u64;
                        cuda_device::ptx_asm!("atom.global.cas.b64 %0, [%1], 0, %2;", out("=l") previous, in("l") invalid as u64, in("l") 1u64, clobber("memory"));
                        if previous == 0 {
                            *invalid.add(1) = id;
                        }
                    } else {
                        let mut pos = layout.offset + id as u64 * layout.strides[axis as usize];
                        let mut rem = lane;
                        let mut d = layout.rank as usize;
                        while d != 0 {
                            d -= 1;
                            if d != axis as usize {
                                let size = *layout.dims.get_unchecked(d);
                                pos += rem % size * *layout.strides.get_unchecked(d);
                                rem /= size;
                            }
                        }
                        let value = full.add(pos as usize);
                        let item = selected.add(slot as usize);
                        if mode == 0 {
                            *item = *value;
                        } else if mode == 1 {
                            *value = *value + *item;
                        } else {
                            *value = *item;
                        }
                    }
                }
                j += 1;
            }
            lane += stride;
        }
    }

    #[kernel]
    pub unsafe fn indexed_f32(
        full: *mut f32,
        selected: *mut f32,
        ids: *const i64,
        invalid: *mut i64,
        layout: View,
        lanes: u64,
        width: u64,
        inner: u64,
        axis: u32,
        select: u32,
        mode: u32,
    ) {
        unsafe {
            indexed(
                full, selected, ids, invalid, layout, lanes, width, inner, axis, select, mode,
            )
        };
    }

    #[kernel]
    pub unsafe fn indexed_f64(
        full: *mut f64,
        selected: *mut f64,
        ids: *const i64,
        invalid: *mut i64,
        layout: View,
        lanes: u64,
        width: u64,
        inner: u64,
        axis: u32,
        select: u32,
        mode: u32,
    ) {
        unsafe {
            indexed(
                full, selected, ids, invalid, layout, lanes, width, inner, axis, select, mode,
            )
        };
    }
}

pub use indexing_kernels::*;
