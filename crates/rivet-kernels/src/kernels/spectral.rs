//! Layout conversions around cuFFT's interleaved complex transform.

use cuda_host::cuda_module;

#[cuda_module]
mod spectral_kernels {
    use super::super::{View, position};
    use core::ops::{Add, Neg};
    use cuda_device::{device, kernel, thread, uniform};

    // Domain tags shared with the host Mapping: real, complex, Hermitian.
    #[device]
    unsafe fn pack<T: Copy + Neg<Output = T>>(
        out: *mut T,
        input: *const T,
        view: View,
        count: u64,
        inner: u64,
        available: u64,
        n: u64,
        domain: u32,
        zero: T,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < count {
            let bin = (i / inner) % n;
            let mirror = domain == 2 && bin > n / 2;
            let src_bin = if mirror { n - bin } else { bin };
            let mut re = zero;
            let mut im = zero;
            if src_bin < available {
                let source = ((i / inner / n) * available + src_bin) * inner + i % inner;
                // SAFETY: source is in the validated input view. A complex
                // sample occupies two logical elements even for strided input.
                unsafe {
                    if domain == 0 {
                        re = *input.add(position(&view, source));
                    } else {
                        re = *input.add(position(&view, 2 * source));
                        if domain != 2 || (bin != 0 && 2 * bin != n) {
                            im = *input.add(position(&view, 2 * source + 1));
                            if mirror {
                                im = -im;
                            }
                        }
                    }
                }
            }
            // SAFETY: distinct threads write disjoint complex samples.
            unsafe {
                *out.add((2 * i) as usize) = re;
                *out.add((2 * i + 1) as usize) = im;
            }
            i += stride;
        }
    }

    #[device]
    unsafe fn unpack<T: Copy + Add<Output = T>>(
        out: *mut T,
        input: *const T,
        count: u64,
        inner: u64,
        width: u64,
        n: u64,
        domain: u32,
        zero: T,
    ) {
        let mut i = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        while i < count {
            let bin = (i / inner) % width;
            let limit = if domain == 2 { n / 2 + 1 } else { n };
            let mut re = zero;
            let mut im = zero;
            if bin < limit {
                let source = ((i / inner / width) * n + bin) * inner + i % inner;
                // SAFETY: source is a complex sample of the contiguous cuFFT result.
                unsafe {
                    re = *input.add((2 * source) as usize);
                    if domain != 0 && (domain != 2 || (bin != 0 && 2 * bin != n)) {
                        im = *input.add((2 * source + 1) as usize);
                        if domain == 2 {
                            re = re + re;
                            im = im + im;
                        }
                    }
                }
            }
            // SAFETY: each thread writes one real or complex output sample.
            unsafe {
                if domain == 0 {
                    *out.add(i as usize) = re;
                } else {
                    *out.add((2 * i) as usize) = re;
                    *out.add((2 * i + 1) as usize) = im;
                }
            }
            i += stride;
        }
    }

    #[kernel]
    pub unsafe fn fft_pack_f32(
        out: *mut f32,
        input: *const f32,
        view: View,
        count: u64,
        inner: u64,
        available: u64,
        n: u64,
        domain: u32,
    ) {
        unsafe { pack(out, input, view, count, inner, available, n, domain, 0.) };
    }

    #[kernel]
    pub unsafe fn fft_unpack_f32(
        out: *mut f32,
        input: *const f32,
        count: u64,
        inner: u64,
        width: u64,
        n: u64,
        domain: u32,
    ) {
        unsafe { unpack(out, input, count, inner, width, n, domain, 0.) };
    }

    #[kernel]
    pub unsafe fn fft_pack_f64(
        out: *mut f64,
        input: *const f64,
        view: View,
        count: u64,
        inner: u64,
        available: u64,
        n: u64,
        domain: u32,
    ) {
        unsafe { pack(out, input, view, count, inner, available, n, domain, 0.) };
    }

    #[kernel]
    pub unsafe fn fft_unpack_f64(
        out: *mut f64,
        input: *const f64,
        count: u64,
        inner: u64,
        width: u64,
        n: u64,
        domain: u32,
    ) {
        unsafe { unpack(out, input, count, inner, width, n, domain, 0.) };
    }
}

pub use spectral_kernels::*;
