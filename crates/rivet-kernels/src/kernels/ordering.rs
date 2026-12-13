//! Stable parallel merges of lane-local indices.

use cuda_host::cuda_module;

#[cuda_module]
mod ordering_kernels {
    use super::super::{View, position};
    use cuda_device::{device, kernel, thread, uniform};

    #[device]
    fn earlier(a: f64, i: u64, b: f64, j: u64, descending: bool) -> bool {
        if a.is_nan() != b.is_nan() {
            !a.is_nan()
        } else if a == b || a.is_nan() {
            i < j
        } else if descending {
            a > b
        } else {
            a < b
        }
    }

    #[device]
    unsafe fn merge<T: Copy + Into<f64>>(
        dst: *mut i64,
        src: *const i64,
        values: *const T,
        view: View,
        count: u64,
        width: u64,
        inner: u64,
        span: u64,
        descending: u32,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < count {
            let column = i / inner % width;
            let base = i - column * inner;
            let start = column / (2 * span) * (2 * span);
            let right = column - start >= span;
            let own = if right { start + span } else { start };
            let other = if right { start } else { start + span };
            let mut lo = other;
            let mut hi = (other + span).min(width);
            // Rank each element in the other sorted half. Original positions
            // break ties, so each output slot receives exactly one write.
            unsafe {
                let id = if span == 1 {
                    column
                } else {
                    *src.add(i as usize) as u64
                };
                let value: f64 = (*values.add(position(&view, base + id * inner))).into();
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let j = if span == 1 {
                        mid
                    } else {
                        *src.add((base + mid * inner) as usize) as u64
                    };
                    let candidate: f64 = (*values.add(position(&view, base + j * inner))).into();
                    if earlier(candidate, j, value, id, descending != 0) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let output = start + (column - own) + (lo - other);
                *dst.add((base + output * inner) as usize) = id as i64;
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn merge_f32(
        dst: *mut i64,
        src: *const i64,
        values: *const f32,
        view: View,
        count: u64,
        width: u64,
        inner: u64,
        span: u64,
        descending: u32,
    ) {
        unsafe {
            merge(
                dst, src, values, view, count, width, inner, span, descending,
            )
        };
    }

    #[kernel]
    pub unsafe fn merge_f64(
        dst: *mut i64,
        src: *const i64,
        values: *const f64,
        view: View,
        count: u64,
        width: u64,
        inner: u64,
        span: u64,
        descending: u32,
    ) {
        unsafe {
            merge(
                dst, src, values, view, count, width, inner, span, descending,
            )
        };
    }
}

pub use ordering_kernels::*;
