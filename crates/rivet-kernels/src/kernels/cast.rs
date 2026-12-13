use cuda_host::cuda_module;

#[cuda_module]
mod cast_kernels {
    use super::super::{View, position};
    use cuda_device::{device, kernel, ptx_asm, thread, uniform};

    #[device]
    unsafe fn read_f16(bits: u16) -> f32 {
        let value;
        unsafe {
            ptx_asm!("cvt.f32.f16 %0, %1;", out("=f") value, in("h") bits);
        }
        value
    }

    #[device]
    unsafe fn write_f16(value: f64, f16c: u32) -> u16 {
        let bits;
        unsafe {
            if f16c != 0 {
                ptx_asm!("cvt.rn.f16.f32 %0, %1;", out("=h") bits, in("f") value as f32);
            } else {
                ptx_asm!("cvt.rn.f16.f64 %0, %1;", out("=h") bits, in("d") value);
            }
        }
        bits
    }

    #[device]
    fn write_bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        if value.is_nan() {
            ((bits >> 16) | 0x40) as u16
        } else {
            (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
        }
    }

    #[device]
    fn write_bf16_f64(value: f64) -> u16 {
        // Match half::bf16::from_f64 by discarding the lower 32 bits.
        if !value.is_finite() {
            write_bf16(value as f32)
        } else {
            write_bf16(f64::from_bits(value.to_bits() & !0xffff_ffff) as f32)
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_u8(out: *mut u8, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_u8(out: *mut u32, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_u8(out: *mut i16, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_u8(out: *mut i32, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_u8(out: *mut i64, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_u8(out: *mut u16, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16_f64(((*a.add(position(&x, i))) as f64) as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_u8(out: *mut u16, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16(((*a.add(position(&x, i))) as f64) as f64, _f16c);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_u8(out: *mut f32, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_u8(out: *mut f64, a: *const u8, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_u32(out: *mut u8, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_u32(out: *mut u32, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_u32(out: *mut i16, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_u32(out: *mut i32, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_u32(out: *mut i64, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_u32(out: *mut u16, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16_f64(((*a.add(position(&x, i))) as f64) as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_u32(out: *mut u16, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16(((*a.add(position(&x, i))) as f64) as f64, _f16c);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_u32(out: *mut f32, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_u32(out: *mut f64, a: *const u32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_i16(out: *mut u8, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_i16(out: *mut u32, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_i16(out: *mut i16, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_i16(out: *mut i32, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_i16(out: *mut i64, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_i16(out: *mut u16, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16_f64(((*a.add(position(&x, i))) as f64) as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_i16(out: *mut u16, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16(((*a.add(position(&x, i))) as f64) as f64, _f16c);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_i16(out: *mut f32, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_i16(out: *mut f64, a: *const i16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_i32(out: *mut u8, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_i32(out: *mut u32, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_i32(out: *mut i16, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_i32(out: *mut i32, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_i32(out: *mut i64, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_i32(out: *mut u16, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16_f64(((*a.add(position(&x, i))) as f64) as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_i32(out: *mut u16, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16(((*a.add(position(&x, i))) as f64) as f64, _f16c);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_i32(out: *mut f32, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_i32(out: *mut f64, a: *const i32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_i64(out: *mut u8, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_i64(out: *mut u32, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_i64(out: *mut i16, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_i64(out: *mut i32, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_i64(out: *mut i64, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_i64(out: *mut u16, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16_f64(((*a.add(position(&x, i))) as f64) as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_i64(out: *mut u16, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16(((*a.add(position(&x, i))) as f64) as f64, _f16c);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_i64(out: *mut f32, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_i64(out: *mut f64, a: *const i64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = ((*a.add(position(&x, i))) as f64) as f64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_bf16(out: *mut u8, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_bf16(out: *mut u32, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_bf16(out: *mut i16, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_bf16(out: *mut i32, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_bf16(out: *mut i64, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_bf16(out: *mut u16, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16_f64(
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as f64,
                );
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_bf16(out: *mut u16, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16(
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as f64,
                    _f16c,
                );
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_bf16(out: *mut f32, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_bf16(out: *mut f64, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) =
                    (f32::from_bits(u32::from(*a.add(position(&x, i))) << 16)) as f64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_f16(out: *mut u8, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (read_f16(*a.add(position(&x, i)))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_f16(out: *mut u32, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (read_f16(*a.add(position(&x, i)))) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_f16(out: *mut i16, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (read_f16(*a.add(position(&x, i)))) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_f16(out: *mut i32, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (read_f16(*a.add(position(&x, i)))) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_f16(out: *mut i64, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (read_f16(*a.add(position(&x, i)))) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_f16(out: *mut u16, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16(read_f16(*a.add(position(&x, i))));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_f16(out: *mut u16, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16((read_f16(*a.add(position(&x, i)))) as f64, _f16c);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_f16(out: *mut f32, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (read_f16(*a.add(position(&x, i)))) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_f16(out: *mut f64, a: *const u16, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (read_f16(*a.add(position(&x, i)))) as f64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_f32(out: *mut u8, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_f32(out: *mut u32, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_f32(out: *mut i16, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_f32(out: *mut i32, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_f32(out: *mut i64, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_f32(out: *mut u16, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16(*a.add(position(&x, i)));
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_f32(out: *mut u16, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16((*a.add(position(&x, i))) as f64, _f16c);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_f32(out: *mut f32, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_f32(out: *mut f64, a: *const f32, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as f64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u8_f64(out: *mut u8, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as u8;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_u32_f64(out: *mut u32, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as u32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i16_f64(out: *mut i16, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as i16;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i32_f64(out: *mut i32, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as i32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_i64_f64(out: *mut i64, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as i64;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_bf16_f64(out: *mut u16, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_bf16_f64((*a.add(position(&x, i))) as f64);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f16_f64(out: *mut u16, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = write_f16((*a.add(position(&x, i))) as f64, _f16c);
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f32_f64(out: *mut f32, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as f32;
                i += stride;
            }
        }
    }

    #[kernel]
    pub unsafe fn cast_to_f64_f64(out: *mut f64, a: *const f64, x: View, n: u64, _f16c: u32) {
        unsafe {
            let mut i = thread::index_1d().get() as u64;
            let stride =
                u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
            while i < n {
                *out.add(i as usize) = (*a.add(position(&x, i))) as f64;
                i += stride;
            }
        }
    }
}

pub use cast_kernels::*;
