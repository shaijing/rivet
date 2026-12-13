//! cuFFT plans run on the allocation's cuda-core stream.
use super::{Buffer, CudaDevice, cuda_error, gemm, unavailable};
use crate::{Error, Result};
use cuda_core::{DeviceBuffer, DeviceCopy, memory};
use cudarc::{
    cublas,
    cufft::{self, FftDirection, sys::cufftType},
};

struct Plan(cufft::sys::cufftHandle);
impl Drop for Plan {
    fn drop(&mut self) {
        // SAFETY: each plan is local to a single call on the bound context.
        let _ = unsafe { cufft::result::destroy(self.0) };
    }
}

impl CudaDevice {
    pub(super) fn prepare_fft<T: DeviceCopy>(
        &self,
        src: &DeviceBuffer<T>,
        outer: usize,
        from: usize,
        to: usize,
    ) -> Result<DeviceBuffer<T>> {
        let len = outer
            .checked_mul(to)
            .ok_or(Error::ShapeElementCountOverflow)?;
        if outer.checked_mul(from) != Some(src.len()) {
            return Err(Error::ShapeElementCountOverflow);
        }
        let out = self.allocate_zeroed(len)?;
        let (rows, n) = if from == to {
            (1, len)
        } else {
            (outer, from.min(to))
        };
        if n != 0 {
            let size = std::mem::size_of::<T>();
            self.context().bind_to_thread().map_err(cuda_error)?;
            for i in 0..rows {
                // SAFETY: the two checked row extents bound each copy.
                // Both allocations belong to this stream and do not overlap.
                unsafe {
                    memory::memcpy_dtod_async(
                        out.cu_deviceptr() + (i * to * size) as u64,
                        src.cu_deviceptr() + (i * from * size) as u64,
                        n * size,
                        self.stream.cu_stream(),
                    )
                }
                .map_err(cuda_error)?;
            }
        }
        Ok(out)
    }

    pub(super) fn fft_in_place(
        &self,
        buffer: &mut Buffer,
        n: usize,
        inner: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<()> {
        // SAFETY: probing vendor libraries neither calls user code nor keeps
        // any symbols from the temporary handles.
        if !unsafe { cufft::sys::is_culib_present() } {
            return Err(unavailable("cuFFT"));
        }
        if scale != 1. && !unsafe { cublas::sys::is_culib_present() } {
            return Err(unavailable("cuBLAS"));
        }
        self.context().bind_to_thread().map_err(cuda_error)?;
        let single = matches!(buffer, Buffer::F32(_));
        let (ty, scalar_bytes) = match buffer {
            Buffer::F32(_) => (cufftType::CUFFT_C2C, 4),
            Buffer::F64(_) => (cufftType::CUFFT_Z2Z, 8),
            _ => {
                return Err(Error::UnsupportedBackendOperation {
                    op: "CUDA FFT dtype",
                });
            }
        };
        let direction = if inverse {
            FftDirection::Inverse
        } else {
            FftDirection::Forward
        };
        let block = n * inner * 2;
        let len = buffer.len();
        let fft_len = i32::try_from(n).map_err(|_| Error::ShapeElementCountOverflow)?;
        let stride = i32::try_from(inner).map_err(|_| Error::ShapeElementCountOverflow)?;
        let runs = i32::try_from(len / 2 / n).map_err(|_| Error::ShapeElementCountOverflow)?;
        let contiguous = inner == 1;
        let plan = Plan(
            if contiguous {
                cufft::result::plan_1d(fft_len, ty, runs)
            } else {
                i32::try_from(n * inner).map_err(|_| Error::ShapeElementCountOverflow)?;
                let mut length = fft_len;
                let mut input = fft_len;
                let mut output = fft_len;
                // SAFETY: rank one with one live entry in each descriptor.
                unsafe {
                    cufft::result::plan_many(
                        1,
                        &mut length,
                        &mut input,
                        stride,
                        1,
                        &mut output,
                        stride,
                        1,
                        ty,
                        stride,
                    )
                }
            }
            .map_err(cuda_error)?,
        );
        // SAFETY: the plan and retained stream belong to the bound context.
        unsafe { cufft::result::set_stream(plan.0, self.stream.cu_stream().cast()) }
            .map_err(cuda_error)?;
        let base = buffer.ptr();
        let step = if contiguous { len } else { block };
        for start in (0..len).step_by(step) {
            let addr = base + (start * scalar_bytes) as u64;
            // SAFETY: the exclusively borrowed, interleaved allocation is
            // CUDA-aligned. Each launch covers exactly one chunk of n*inner
            // complex values (or all contiguous chunks). cuFFT supports
            // identical input/output pointers for C2C and Z2Z. Scaling and
            // retirement follow execution on the same stream.
            unsafe {
                match single {
                    true => cufft::result::exec_c2c(
                        plan.0,
                        addr as *mut _,
                        addr as *mut _,
                        direction as i32,
                    ),
                    false => cufft::result::exec_z2z(
                        plan.0,
                        addr as *mut _,
                        addr as *mut _,
                        direction as i32,
                    ),
                }
            }
            .map_err(cuda_error)?;
            self.count_kernel();
        }
        if scale != 1. {
            let blas = gemm::Plan::handle(self)?;
            // SAFETY: the cached handle stays in host pointer mode. The scalar
            // is copied during submission. len real elements at stride one
            // exactly span the borrowed allocation on the cuFFT stream.
            unsafe {
                match single {
                    true => cublas::sys::cublasSscal_v2_64(
                        blas.raw,
                        len as i64,
                        &(scale as f32),
                        base as *mut f32,
                        1,
                    ),
                    false => cublas::sys::cublasDscal_v2_64(
                        blas.raw,
                        len as i64,
                        &scale,
                        base as *mut f64,
                        1,
                    ),
                }
            }
            .result()
            .map_err(cuda_error)?;
            self.count_kernel();
        }
        Ok(())
    }
}
