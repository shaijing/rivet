use super::*;
use solver::{
    cublasFillMode_t::CUBLAS_FILL_MODE_LOWER as LOWER,
    cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR as VECTORS,
};

macro_rules! handlers {
    ($($op:ident),*) => {
        pub(super) fn register(client: &PjrtClient) -> rivet_pjrt::Result<()> {
            $(
                struct $op;
                impl CudaHandler for $op {
                    const NAME: &'static str = crate::ir::vendor_target(OpId::$op,crate::LoweringTarget::Cuda).unwrap();
                    fn execute(frame: &FfiCallFrame<'_>, stream:FfiStream) -> Result<()> {
                        run(OpId::$op, frame, stream)
                    }
                }
                client.register_cuda_handler::<$op>()?;
            )*
            Ok(())
        }
    };
}
handlers!(Cholesky, Lu, Qr, Svd, Eigh);

// Free scratch in stream order, including when a library reports an error.
struct Scratch {
    stream: cu::CUstream,
    allocations: Vec<u64>,
}
impl Scratch {
    fn alloc<T>(&mut self, count: usize) -> Result<*mut T> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(invalid)?;
        let mut ptr = 0;
        // SAFETY: the enclosing stream guard keeps the CUDA context active.
        unsafe {
            check!(cu::cuMemAllocAsync(&mut ptr, bytes.max(1), self.stream));
        }
        self.allocations.push(ptr);
        Ok(ptr as *mut T)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        for ptr in self.allocations.drain(..) {
            // SAFETY: each allocation belongs to this stream and is freed once.
            unsafe {
                cu::cuMemFreeAsync(ptr, self.stream);
            }
        }
    }
}

struct Call {
    op: OpId,
    m: i32,
    n: i32,
    input: u64,
    out: [u64; 3],
    stream: cu::CUstream,
}

impl Call {
    fn pack(&self, h: &mut Handles, a: u64, piv: u64, double: bool) -> Result<()> {
        use std::sync::OnceLock;
        static IMAGE: OnceLock<std::result::Result<cudarc::nvrtc::Ptx, String>> = OnceLock::new();
        let (mode, p, l, u) = match self.op {
            OpId::Cholesky => (0i32, 0, 0, 0),
            OpId::Qr => (1, 0, 0, self.out[1]),
            OpId::Lu => (2, self.out[0], self.out[1], self.out[2]),
            _ => return Err(invalid()),
        };
        let (m, n) = (self.m, self.n);
        let blocks = ((m as u64 * n as u64).max(m as u64).div_ceil(256)).min(65535) as u32;
        let mut args = [
            (&raw const mode).cast_mut().cast::<c_void>(),
            (&raw const m).cast_mut().cast(),
            (&raw const n).cast_mut().cast(),
            (&raw const a).cast_mut().cast(),
            (&raw const p).cast_mut().cast(),
            (&raw const l).cast_mut().cast(),
            (&raw const u).cast_mut().cast(),
            (&raw const piv).cast_mut().cast(),
        ];
        // SAFETY: the parameter order matches factors.cu. The PTX image is
        // NUL-terminated and persists across CUDA contexts. All pointers are
        // device allocations on this stream, sized by the validated signature.
        unsafe {
            if h.module.is_null() {
                let image = IMAGE
                    .get_or_init(|| {
                        cudarc::nvrtc::compile_ptx(include_str!("factors.cu"))
                            .map_err(|e| format!("{e:?}"))
                    })
                    .as_ref()
                    .map_err(|e| FfiError::internal(e.clone()))?;
                check!(cu::cuModuleLoadData(
                    &mut h.module,
                    image
                        .as_bytes()
                        .ok_or_else(|| FfiError::internal("missing NVRTC image"))?
                        .as_ptr()
                        .cast()
                ));
            }
            let mut fun = null_mut();
            let symbol = if double { c"pack_f64" } else { c"pack_f32" };
            check!(cu::cuModuleGetFunction(&mut fun, h.module, symbol.as_ptr()));
            check!(cu::cuLaunchKernel(
                fun,
                blocks,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                null_mut()
            ));
        }
        Ok(())
    }
}

fn run(op: OpId, frame: &FfiCallFrame<'_>, stream: FfiStream) -> Result<()> {
    let (a, outputs) = super::super::lapack::buffers(op, frame)?;
    let &[m, n] = a.dimensions() else {
        return Err(invalid());
    };
    let input = address(&a)?;
    let mut out = [0; 3];
    for (i, b) in outputs.iter().enumerate() {
        let ptr = address(b)?;
        if b.element_count()? > 0 && (ptr == input || out[..i].contains(&ptr)) {
            return Err(invalid());
        }
        out[i] = ptr;
    }
    on_stream(stream, |h, stream| {
        let call = Call {
            op,
            m: m as i32,
            n: n as i32,
            input,
            out,
            stream,
        };
        // SAFETY: the shared signature check validated the dimensions and
        // all buffer types. The current context owns the stream and handles.
        unsafe {
            if m == 0 || n == 0 {
                if op == OpId::Lu && m != 0 {
                    let double = a.element_type() == FfiBufferType::F64;
                    check!(cu::cuMemsetD8Async(
                        out[0],
                        0,
                        outputs[0].element_count()? * if double { 8 } else { 4 },
                        stream
                    ));
                    call.pack(h, 0, 0, double)?;
                }
                return Ok(());
            }
            if h.solver.is_null() {
                check!(solver::cusolverDnCreate(&mut h.solver));
            }
            check!(solver::cusolverDnSetStream(h.solver, stream.cast()));
            match a.element_type() {
                FfiBufferType::F32 => call.single(h),
                FfiBufferType::F64 => call.double(h),
                _ => Err(invalid()),
            }
        }
    })
}

macro_rules! routines {
    ($method:ident,$t:ty,$potrf:ident,$potrf_size:ident,$getrf:ident,$getrf_size:ident,
     $geqrf:ident,$geqrf_size:ident,$orgqr:ident,$orgqr_size:ident,
     $gesvd:ident,$gesvd_size:ident,$syevd:ident,$syevd_size:ident) => {
        impl Call {
            unsafe fn $method(&self, h: &mut Handles) -> Result<()> {
                let Self {
                    op,
                    m,
                    n,
                    input,
                    out,
                    stream,
                } = *self;
                let k = m.min(n);
                let mut tmp = Scratch {
                    stream,
                    allocations: vec![],
                };
                let info = tmp.alloc::<i32>(2)?;
                let size = size_of::<$t>();
                let count = m as usize * n as usize;
                let a = match op {
                    OpId::Cholesky => out[0] as *mut $t,
                    OpId::Eigh => out[1] as *mut $t,
                    OpId::Qr if m >= n => out[0] as *mut $t,
                    _ => tmp.alloc::<$t>(count)?,
                };
                let handle = h.solver;
                let mut len = 0;
                let mut status = [0i32; 2];
                // SAFETY: A has m*n entries in column-major order, except wide
                // SVD which uses its transpose. Each workspace is sized by
                // the corresponding cuSOLVER query. No input is overwritten.
                unsafe {
                    check!(cu::cuMemcpyDtoDAsync_v2(
                        a as u64,
                        input,
                        count * size,
                        stream
                    ));
                    match op {
                        OpId::Cholesky => {
                            check!(solver::$potrf_size(handle, LOWER, n, a, n, &mut len));
                            let work = tmp.alloc::<$t>(len as usize)?;
                            check!(solver::$potrf(handle, LOWER, n, a, n, work, len, info));
                            self.pack(h, a as u64, 0, size == 8)?;
                        }
                        OpId::Eigh => {
                            let w = out[0] as *mut $t;
                            check!(solver::$syevd_size(
                                handle, VECTORS, LOWER, n, a, n, w, &mut len
                            ));
                            let work = tmp.alloc::<$t>(len as usize)?;
                            check!(solver::$syevd(
                                handle, VECTORS, LOWER, n, a, n, w, work, len, info
                            ));
                        }
                        OpId::Lu => {
                            let piv = tmp.alloc::<i32>(k as usize)?;
                            check!(solver::$getrf_size(handle, m, n, a, m, &mut len));
                            let work = tmp.alloc::<$t>(len as usize)?;
                            check!(solver::$getrf(handle, m, n, a, m, work, piv, info));
                            check!(cu::cuMemsetD8Async(
                                out[0],
                                0,
                                m as usize * m as usize * size,
                                stream
                            ));
                            self.pack(h, a as u64, piv as u64, size == 8)?;
                        }
                        OpId::Qr => {
                            let tau = tmp.alloc::<$t>(k as usize)?;
                            check!(solver::$geqrf_size(handle, m, n, a, m, &mut len));
                            let mut other = 0;
                            check!(solver::$orgqr_size(handle, m, k, k, a, m, tau, &mut other));
                            let work = tmp.alloc::<$t>(len.max(other) as usize)?;
                            check!(solver::$geqrf(handle, m, n, a, m, tau, work, len, info));
                            self.pack(h, a as u64, 0, size == 8)?;
                            check!(solver::$orgqr(
                                handle,
                                m,
                                k,
                                k,
                                a,
                                m,
                                tau,
                                work,
                                other,
                                info.add(1)
                            ));
                            if m < n {
                                check!(cu::cuMemcpyDtoDAsync_v2(
                                    out[0],
                                    a as u64,
                                    m as usize * k as usize * size,
                                    stream
                                ));
                            }
                        }
                        OpId::Svd => {
                            let (rows, u, vt) = if m >= n {
                                (m, out[0], out[2])
                            } else {
                                (n, out[2], out[0])
                            };
                            check!(solver::$gesvd_size(handle, rows, k, &mut len));
                            let work = tmp.alloc::<$t>(len as usize)?;
                            check!(solver::$gesvd(
                                handle,
                                b'S' as _,
                                b'S' as _,
                                rows,
                                k,
                                a,
                                rows,
                                out[1] as *mut $t,
                                u as *mut $t,
                                rows,
                                vt as *mut $t,
                                k,
                                work,
                                len,
                                null_mut(),
                                info
                            ));
                        }
                        _ => return Err(invalid()),
                    }
                    // Preserve LAPACK failure semantics. Only the small devInfo
                    // array crosses to the host, never the factor matrices.
                    check!(cu::cuMemcpyDtoHAsync_v2(
                        status.as_mut_ptr().cast(),
                        info as u64,
                        if op == OpId::Qr { 8 } else { 4 },
                        stream
                    ));
                    check!(cu::cuStreamSynchronize(stream));
                }
                for value in status {
                    if value > 0 && op == OpId::Cholesky {
                        return Err(FfiError::invalid_argument(format!(
                            "matrix is not positive definite at minor {value}"
                        )));
                    }
                    if value < 0 || (value > 0 && op != OpId::Lu) {
                        return Err(FfiError::internal(format!(
                            "cuSOLVER {op} failed with info {value}"
                        )));
                    }
                }
                Ok(())
            }
        }
    };
}
routines!(
    single,
    f32,
    cusolverDnSpotrf,
    cusolverDnSpotrf_bufferSize,
    cusolverDnSgetrf,
    cusolverDnSgetrf_bufferSize,
    cusolverDnSgeqrf,
    cusolverDnSgeqrf_bufferSize,
    cusolverDnSorgqr,
    cusolverDnSorgqr_bufferSize,
    cusolverDnSgesvd,
    cusolverDnSgesvd_bufferSize,
    cusolverDnSsyevd,
    cusolverDnSsyevd_bufferSize
);
routines!(
    double,
    f64,
    cusolverDnDpotrf,
    cusolverDnDpotrf_bufferSize,
    cusolverDnDgetrf,
    cusolverDnDgetrf_bufferSize,
    cusolverDnDgeqrf,
    cusolverDnDgeqrf_bufferSize,
    cusolverDnDorgqr,
    cusolverDnDorgqr_bufferSize,
    cusolverDnDgesvd,
    cusolverDnDgesvd_bufferSize,
    cusolverDnDsyevd,
    cusolverDnDsyevd_bufferSize
);
