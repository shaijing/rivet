//! cuBLAS contracts dense matrices and equal batch prefixes. The generated
//! CUDA matrix kernel handles broadcasts, vector promotion and empty K.
use super::{Buffer, CudaDevice, CudaTensor, Error, Result, Shape, cuda_error};
use cuda_core::Stream;
use cudarc::cublas::{
    result,
    sys::{self, cublasOperation_t::CUBLAS_OP_N},
};
use std::sync::{Arc, OnceLock};

/// A fixed-stream handle with immutable pointer mode.
#[derive(Debug)]
pub(crate) struct Blas {
    pub(super) raw: sys::cublasHandle_t,
    stream: Arc<Stream>,
}

// SAFETY: cuBLAS supports concurrent submissions. The handle configuration
// is immutable after construction and all callers bind the owning context.
unsafe impl Send for Blas {}
unsafe impl Sync for Blas {}
impl Drop for Blas {
    fn drop(&mut self) {
        if self.stream.context().bind_to_thread().is_ok() {
            // SAFETY: the last owner releases the handle before its stream.
            let _ = unsafe { result::destroy_handle(self.raw) };
        }
    }
}

impl Blas {
    fn for_stream(device: &CudaDevice, device_scalars: bool) -> Result<Arc<Self>> {
        let slot = if device_scalars {
            &device.blas_device_scalars
        } else {
            &device.blas
        };
        let mut cache = slot.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(handle) = cache.as_ref() {
            return Ok(handle.clone());
        }
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        // SAFETY: probe the library without retaining any symbol.
        if !*AVAILABLE.get_or_init(|| unsafe { sys::is_culib_present() }) {
            return Err(Error::Cuda("cuBLAS is unavailable".into()));
        }
        device.context().bind_to_thread().map_err(cuda_error)?;
        let handle = Blas {
            raw: result::create_handle().map_err(cuda_error)?,
            stream: device.stream().clone(),
        };
        // SAFETY: the retained stream belongs to the current context.
        unsafe { result::set_stream(handle.raw, handle.stream.cu_stream().cast()) }
            .map_err(cuda_error)?;
        if device_scalars {
            // SAFETY: pointer mode is selected before the handle is published.
            unsafe {
                sys::cublasSetPointerMode_v2(
                    handle.raw,
                    sys::cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE,
                )
            }
            .result()
            .map_err(cuda_error)?;
        }
        Ok(cache.insert(Arc::new(handle)).clone())
    }

    pub(super) fn vector_scalar(
        d: &CudaDevice,
        x: &CudaTensor,
        y: Option<&CudaTensor>,
        l1: bool,
    ) -> Result<CudaTensor> {
        if !Arc::ptr_eq(x.device().stream(), d.stream())
            || y.is_some_and(|rhs| {
                !Arc::ptr_eq(rhs.device().stream(), d.stream())
                    || rhs.elem_count() != x.elem_count()
                    || rhs.dtype() != x.dtype()
            })
        {
            return Err(Error::DeviceMismatch);
        }
        let shape = Shape::from(());
        let out = Buffer::zeros(d, 1, x.dtype())?;
        let n = i64::try_from(x.elem_count()).map_err(|_| Error::ShapeElementCountOverflow)?;
        if n == 0 {
            return d.wrap(shape, out);
        }
        let handle = Self::for_stream(d, true)?;
        d.context().bind_to_thread().map_err(cuda_error)?;
        macro_rules! execute {
            ($ty:ty, $dot:ident, $asum:ident, $nrm2:ident) => {{
                let input = x.buffer().ptr() as *const $ty;
                let output = out.ptr() as *mut $ty;
                // SAFETY: buffers have matching types and extents and share
                // the handle's stream. Device pointer mode keeps out on GPU.
                unsafe {
                    if let Some(y) = y {
                        sys::$dot(
                            handle.raw,
                            n,
                            input,
                            1,
                            y.buffer().ptr() as *const $ty,
                            1,
                            output,
                        )
                    } else if l1 {
                        sys::$asum(handle.raw, n, input, 1, output)
                    } else {
                        sys::$nrm2(handle.raw, n, input, 1, output)
                    }
                }
            }};
        }
        match x.buffer() {
            Buffer::F32(_) => execute!(f32, cublasSdot_v2_64, cublasSasum_v2_64, cublasSnrm2_v2_64),
            Buffer::F64(_) => execute!(f64, cublasDdot_v2_64, cublasDasum_v2_64, cublasDnrm2_v2_64),
            _ => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_vector_scalar",
                    dtype: x.dtype(),
                });
            }
        }
        .result()
        .map_err(cuda_error)?;
        d.count_kernel();
        d.wrap(shape, out)
    }
}

pub(crate) struct Plan {
    rows: i32,
    cols: i32,
    inner: i32,
    batch: i32,
}
impl Plan {
    pub fn for_operands(lhs: &Shape, rhs: &Shape) -> Option<Self> {
        let [a @ .., m, k] = lhs.dims() else {
            return None;
        };
        let [b @ .., l, n] = rhs.dims() else {
            return None;
        };
        if a != b || k != l || *k == 0 || *m == 0 || *n == 0 || lhs.elem_count() == 0 {
            return None;
        }
        Some(Self {
            rows: (*m).try_into().ok()?,
            cols: (*n).try_into().ok()?,
            inner: (*k).try_into().ok()?,
            batch: a.iter().product::<usize>().try_into().ok()?,
        })
    }
    pub fn handle(device: &CudaDevice) -> Result<Arc<Blas>> {
        Blas::for_stream(device, false)
    }

    pub fn run(
        &self,
        handle: &Blas,
        d: &CudaDevice,
        x: &CudaTensor,
        y: &CudaTensor,
        spec: &Shape,
    ) -> Result<CudaTensor> {
        self.run_scaled(handle, d, (x, y), spec, None, (1., 0.))
    }

    pub(super) fn run_scaled(
        &self,
        handle: &Blas,
        d: &CudaDevice,
        (x, y): (&CudaTensor, &CudaTensor),
        spec: &Shape,
        seed: Option<Buffer>,
        (alpha, beta): (f64, f64),
    ) -> Result<CudaTensor> {
        if !Arc::ptr_eq(&handle.stream, d.stream())
            || !Arc::ptr_eq(d.stream(), x.device().stream())
            || !Arc::ptr_eq(d.stream(), y.device().stream())
        {
            return Err(Error::DeviceMismatch);
        }
        let len = spec.checked_elem_count()?;
        // View row-major X Y as column-major Yᵀ Xᵀ.
        let (m, n, k) = (self.cols, self.rows, self.inner);
        let stride_a = i64::from(m) * i64::from(k);
        let stride_b = i64::from(n) * i64::from(k);
        let stride_c = i64::from(m) * i64::from(n);
        let extent = |s: i64| {
            s.checked_mul(self.batch.into())
                .and_then(|v| usize::try_from(v).ok())
        };
        if extent(stride_a) != Some(y.elem_count())
            || extent(stride_b) != Some(x.elem_count())
            || extent(stride_c) != Some(len)
        {
            return Err(Error::Cuda("invalid cuBLAS matrix extents".into()));
        }
        d.context().bind_to_thread().map_err(cuda_error)?;
        let out = match seed {
            Some(out)
                if out.len() == len && out.dtype() == x.dtype() && out.context() == d.context() =>
            {
                out
            }
            Some(_) => return Err(Error::DeviceMismatch),
            None if beta == 0. => Buffer::zeros(d, len, x.dtype())?,
            None => {
                return Err(Error::InvalidArgument {
                    op: "cuda_gemm",
                    reason: "missing addend",
                });
            }
        };
        macro_rules! product {
            ($ty:ty, $single:ident, $batch:ident) => {{
                let a = y.buffer().ptr() as *const $ty;
                let b = x.buffer().ptr() as *const $ty;
                let c = out.ptr() as *mut $ty;
                // SAFETY: matching typed operands, checked extents and a fresh
                // output on one stream. Host scalars are copied on submission.
                unsafe {
                    if self.batch == 1 {
                        result::$single(
                            handle.raw,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            m,
                            n,
                            k,
                            &(alpha as $ty),
                            a,
                            m,
                            b,
                            k,
                            &(beta as $ty),
                            c,
                            m,
                        )
                    } else {
                        result::$batch(
                            handle.raw,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            m,
                            n,
                            k,
                            &(alpha as $ty),
                            a,
                            m,
                            stride_a,
                            b,
                            k,
                            stride_b,
                            &(beta as $ty),
                            c,
                            m,
                            stride_c,
                            self.batch,
                        )
                    }
                }
            }};
        }
        match (x.buffer(), y.buffer()) {
            (Buffer::F32(_), Buffer::F32(_)) => product!(f32, sgemm, sgemm_strided_batched),
            (Buffer::F64(_), Buffer::F64(_)) => product!(f64, dgemm, dgemm_strided_batched),
            _ => return Err(Error::Cuda("cuBLAS operand types differ".into())),
        }
        .map_err(cuda_error)?;
        d.count_kernel();
        d.wrap(spec.clone(), out)
    }
}

impl super::CudaStorage {
    pub(crate) fn structured(
        &self,
        layout: &crate::Layout,
        rhs: &Self,
        right: &crate::Layout,
        options: crate::TriangularOptions,
        solve: bool,
        symmetric: bool,
    ) -> Result<Self> {
        use crate::backend::{BackendDevice, BackendStorage};
        use sys::{
            cublasDiagType_t::*, cublasFillMode_t::*, cublasOperation_t::*, cublasSideMode_t::*,
        };
        let [rows, cols] = *right.dims() else {
            return Err(Error::InvalidRank {
                expected: 2,
                actual: right.dims().len(),
            });
        };
        let left = options.side == crate::MatrixSide::Left;
        let size = if left { rows } else { cols };
        if layout.dims() != [size, size] {
            return Err(Error::MatmulShapeMismatch {
                lhs: layout.dims().to_vec(),
                rhs: right.dims().to_vec(),
            });
        }
        let device = self.device();
        if rows == 0 || cols == 0 {
            return BackendDevice::zeros(device, right.shape(), self.dtype());
        }
        // Transposing the row-major equation swaps the side and stored triangle.
        let side = if left {
            CUBLAS_SIDE_RIGHT
        } else {
            CUBLAS_SIDE_LEFT
        };
        let uplo = if options.upper {
            CUBLAS_FILL_MODE_LOWER
        } else {
            CUBLAS_FILL_MODE_UPPER
        };
        let diag = if options.unit_diagonal {
            CUBLAS_DIAG_UNIT
        } else {
            CUBLAS_DIAG_NON_UNIT
        };
        let trans = if options.transpose {
            CUBLAS_OP_T
        } else {
            CUBLAS_OP_N
        };
        let m = i32::try_from(cols).map_err(|_| Error::ShapeElementCountOverflow)?;
        let n = i32::try_from(rows).map_err(|_| Error::ShapeElementCountOverflow)?;
        let lda = if left { n } else { m };
        let a = self.dense(layout, device)?;
        let b = rhs.dense(right, device)?;
        let out = if solve {
            b.copy_buffer(device)?
        } else {
            Buffer::zeros(device, b.elem_count(), self.dtype())?
        };
        let handle = Plan::handle(device)?;
        device.context().bind_to_thread().map_err(cuda_error)?;
        macro_rules! run {
            ($ty:ty, $symm:ident,$trmm:ident,$trsm:ident) => {{
                let x = a.buffer().ptr() as *const $ty;
                let y = b.buffer().ptr() as *const $ty;
                let z = out.ptr() as *mut $ty;
                // SAFETY: A is square, B and the private output are m by n
                // in column-major order. All allocations use this stream.
                unsafe {
                    if symmetric {
                        sys::$symm(handle.raw, side, uplo, m, n, &1., x, lda, y, m, &0., z, m)
                    } else if solve {
                        sys::$trsm(handle.raw, side, uplo, trans, diag, m, n, &1., x, lda, z, m)
                    } else {
                        sys::$trmm(
                            handle.raw, side, uplo, trans, diag, m, n, &1., x, lda, y, m, z, m,
                        )
                    }
                }
            }};
        }
        match (a.buffer(), b.buffer()) {
            (Buffer::F32(_), Buffer::F32(_)) => {
                run!(f32, cublasSsymm_v2, cublasStrmm_v2, cublasStrsm_v2)
            }
            (Buffer::F64(_), Buffer::F64(_)) => {
                run!(f64, cublasDsymm_v2, cublasDtrmm_v2, cublasDtrsm_v2)
            }
            _ => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "structured",
                    dtype: self.dtype(),
                });
            }
        }
        .result()
        .map_err(cuda_error)?;
        device.count_kernel();
        device
            .wrap(right.shape().clone(), out)
            .map(Self::from_buffer)
    }
}

impl super::CudaStorage {
    /// Batched LU solve. The tensor layer presents transposed views so each
    /// dense copy is a column-major matrix in cuBLAS's preferred precision.
    pub(crate) fn solve_f64(
        &self,
        layout: &crate::Layout,
        rhs: &Self,
        right: &crate::Layout,
    ) -> Result<Self> {
        use crate::{DType, backend::BackendStorage};
        let device = self.device();
        let [batch @ .., m, n] = layout.dims() else {
            return Err(Error::StorageOutOfBounds);
        };
        let [rhs_batch @ .., cols, rows] = right.dims() else {
            return Err(Error::StorageOutOfBounds);
        };
        if self.dtype() != DType::F64
            || rhs.dtype() != DType::F64
            || m != n
            || rows != n
            || batch != rhs_batch
            || *n == 0
        {
            return Err(Error::StorageOutOfBounds);
        }
        let count = crate::shape::checked_element_count(batch)?;
        let batches = i32::try_from(count).map_err(|_| Error::ShapeElementCountOverflow)?;
        let order = i32::try_from(*n).map_err(|_| Error::ShapeElementCountOverflow)?;
        let nrhs = i32::try_from(*cols).map_err(|_| Error::ShapeElementCountOverflow)?;
        let a = self.copy_to(layout, device)?;
        let b = rhs.copy_to(right, device)?;
        if count == 0 {
            return Ok(b);
        }
        let pointers = |x: &Self| {
            let base = x.allocation.data.ptr();
            let bytes = x.allocation.data.bytes() / count;
            let addresses = (0..count)
                .map(|i| base + (i * bytes) as u64)
                .collect::<Vec<_>>();
            device.upload_host(Arc::new(addresses), |v| Ok(v.as_slice()))
        };
        let matrices = pointers(&a)?;
        let pivot = device.zeros([count, *n], DType::I32)?;
        let status = device.zeros(count, DType::I32)?;
        let blas = Plan::handle(device)?;
        device.context().bind_to_thread().map_err(cuda_error)?;
        // SAFETY: each pointer addresses a distinct private n x n matrix.
        // Both pivot and status have their full batch extents.
        unsafe {
            sys::cublasDgetrfBatched(
                blas.raw,
                order,
                matrices.cu_deviceptr() as *const *mut f64,
                order,
                pivot.buffer().ptr() as *mut i32,
                status.buffer().ptr() as *mut i32,
                batches,
            )
        }
        .result()
        .map_err(cuda_error)?;
        device.count_kernel();
        for (i, code) in status.to_cpu()?.to_vec::<i32>()?.into_iter().enumerate() {
            if code < 0 {
                return Err(Error::Cuda(format!("getrf rejected parameter {}", -code)));
            }
            if code > 0 {
                let index = (code - 1) as usize;
                return Err(if batch.is_empty() {
                    Error::SingularMatrix { index }
                } else {
                    Error::BatchedSingularMatrix { batch: i, index }
                });
            }
        }
        if nrhs != 0 {
            let solutions = pointers(&b)?;
            let mut info = 0i32;
            // SAFETY: the factored matrices and pivots are unchanged. Each
            // right-hand side is a private n x nrhs output on this stream.
            unsafe {
                sys::cublasDgetrsBatched(
                    blas.raw,
                    CUBLAS_OP_N,
                    order,
                    nrhs,
                    matrices.cu_deviceptr() as *const *const f64,
                    order,
                    pivot.buffer().ptr() as *const i32,
                    solutions.cu_deviceptr() as *const *mut f64,
                    order,
                    &mut info,
                    batches,
                )
            }
            .result()
            .map_err(cuda_error)?;
            device.count_kernel();
            if info != 0 {
                return Err(Error::Cuda(format!("getrs rejected parameter {}", -info)));
            }
        }
        Ok(b)
    }
}
