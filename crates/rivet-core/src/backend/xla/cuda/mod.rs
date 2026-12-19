//! CUDA PJRT calls use the stream's context.
//! Keep handles thread-local so concurrent launches cannot change each other's stream.

use std::{cell::RefCell, collections::HashMap, ffi::c_void, ptr::null_mut};

use cudarc::{cublas::sys as blas, cusolver::sys as solver, driver::sys as cu};

use rivet_pjrt::{PjrtClient, ffi::*};

use crate::OpId;

type Result<T> = std::result::Result<T, FfiError>;
macro_rules! check {
    ($call:expr) => {{
        let status = $call;
        if status as i32 != 0 {
            return Err(FfiError::internal(format!(
                "{}: {status:?}",
                stringify!($call)
            )));
        }
    }};
}
pub(super) mod factor;

pub(super) fn register(client: &PjrtClient) -> rivet_pjrt::Result<()> {
    client.register_cuda_handler::<Gemm>()?;
    super::vendor_ffi::register(client)
}

fn invalid() -> FfiError {
    FfiError::invalid_argument("invalid CUDA linear algebra signature")
}

// Context activation is scoped even if a library call fails.
struct Current;
impl Drop for Current {
    fn drop(&mut self) {
        let mut prev = null_mut();
        // SAFETY: each guard owns one successful push on this thread.
        unsafe {
            cu::cuCtxPopCurrent_v2(&mut prev);
        }
    }
}
struct Handles {
    ctx: cu::CUcontext,
    blas: blas::cublasHandle_t,
    solver: solver::cusolverDnHandle_t,
    module: cu::CUmodule,
}
impl Drop for Handles {
    fn drop(&mut self) {
        // SAFETY: handles belong to this context and this thread only.
        // During process shutdown the driver may already have released it.
        unsafe {
            if cu::cuCtxPushCurrent_v2(self.ctx) as i32 != 0 {
                return;
            }
            let _guard = Current;
            if !self.blas.is_null() {
                blas::cublasDestroy_v2(self.blas);
            }
            if !self.solver.is_null() {
                solver::cusolverDnDestroy(self.solver);
            }
            if !self.module.is_null() {
                cu::cuModuleUnload(self.module);
            }
        }
    }
}

fn on_stream(
    stream: FfiStream,
    f: impl FnOnce(&mut Handles, cu::CUstream) -> Result<()>,
) -> Result<()> {
    thread_local! {
        static CACHE: RefCell<HashMap<cu::CUcontext, Handles>> = RefCell::new(HashMap::new());
    }
    if stream.is_null() {
        return Err(invalid());
    }
    let stream = stream.cast();
    let mut ctx = null_mut();
    // SAFETY: PJRT supplies a live CUDA stream for the duration of this call.
    unsafe {
        check!(cu::cuStreamGetCtx(stream, &mut ctx));
        check!(cu::cuCtxPushCurrent_v2(ctx));
    }
    let _guard = Current;
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let h = cache.entry(ctx).or_insert_with(|| Handles {
            ctx,
            blas: null_mut(),
            solver: null_mut(),
            module: null_mut(),
        });
        f(h, stream)
    })
}

// Validate device pointers without ever constructing a host slice.
fn address(b: &FfiBuffer<'_>) -> Result<u64> {
    let size = match b.element_type() {
        FfiBufferType::F32 => 4,
        FfiBufferType::F64 => 8,
        _ => return Err(invalid()),
    };
    let bytes = b.element_count()?.checked_mul(size).ok_or_else(invalid)?;
    // SAFETY: b is borrowed from the current execution frame.
    let ptr = unsafe { b.data() } as usize;
    if bytes != 0
        && (ptr == 0
            || !ptr.is_multiple_of(size)
            || ptr.checked_add(bytes).is_none()
            || bytes > isize::MAX as usize)
    {
        return Err(invalid());
    }
    Ok(ptr as u64)
}

fn with_blas(
    stream: FfiStream,
    f: impl FnOnce(blas::cublasHandle_t, cu::CUstream) -> Result<()>,
) -> Result<()> {
    on_stream(stream, |h, stream| {
        // SAFETY: each thread has a private handle in the active CUDA context.
        unsafe {
            if h.blas.is_null() {
                check!(blas::cublasCreate_v2(&mut h.blas));
            }
            check!(blas::cublasSetStream_v2(h.blas, stream.cast()));
        }
        f(h.blas, stream)
    })
}

/// Opt-in row-major GEMM for standalone modules. Matmul still lowers to Dot.
struct Gemm;
impl CudaHandler for Gemm {
    const NAME: &'static str = "rivet_cuda_gemm_v1";
    fn execute(frame: &FfiCallFrame<'_>, stream: FfiStream) -> Result<()> {
        use cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N;
        if frame.input_count() != 2 || frame.output_count() != 1 {
            return Err(invalid());
        }
        let FfiInput::Buffer { buffer: a } = frame.input(0)?;
        let FfiInput::Buffer { buffer: b } = frame.input(1)?;
        let FfiOutput::Buffer { buffer: y } = frame.output(0)?;
        let (&[m, k], &[inner, n]) = (a.dimensions(), b.dimensions()) else {
            return Err(invalid());
        };
        if k != inner
            || y.dimensions() != [m, n]
            || [m, k, n].iter().any(|&d| d < 0 || d > i32::MAX as i64)
            || a.element_type() != b.element_type()
            || a.element_type() != y.element_type()
        {
            return Err(invalid());
        }
        let (ap, bp, yp) = (address(&a)?, address(&b)?, address(&y)?);
        if m == 0 || n == 0 {
            return Ok(());
        }
        if yp == ap || yp == bp {
            return Err(invalid());
        }
        let (m, n, k) = (m as i32, n as i32, k as i32);
        with_blas(stream, |handle, stream| {
            // SAFETY: the checked row-major matrices are column-major
            // transposes. Compute Y^T = B^T A^T in the result buffer.
            unsafe {
                macro_rules! product {
                    ($t:ty,$gemm:ident) => {{
                        if k == 0 {
                            check!(cu::cuMemsetD8Async(
                                yp,
                                0,
                                y.element_count()? * size_of::<$t>(),
                                stream
                            ));
                        } else {
                            check!(blas::$gemm(
                                handle,
                                CUBLAS_OP_N,
                                CUBLAS_OP_N,
                                n,
                                m,
                                k,
                                &(1. as $t),
                                bp as *const $t,
                                n,
                                ap as *const $t,
                                k,
                                &(0. as $t),
                                yp as *mut $t,
                                n
                            ));
                        }
                    }};
                }
                match a.element_type() {
                    FfiBufferType::F32 => product!(f32, cublasSgemm_v2),
                    FfiBufferType::F64 => product!(f64, cublasDgemm_v2),
                    _ => return Err(invalid()),
                }
            }
            Ok(())
        })
    }
}
