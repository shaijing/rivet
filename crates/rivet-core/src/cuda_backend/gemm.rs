//! cuBLAS contracts dense matrices and equal batch prefixes. The generated
//! CUDA matrix kernel handles broadcasts, vector promotion and empty K.
use super::{Buffer, CudaDevice, CudaTensor, Error, Result, Shape, cuda_error};
use cuda_core::Stream;
use cudarc::cublas::{
    result,
    sys::{self, cublasOperation_t::CUBLAS_OP_N},
};
use std::sync::{Arc, OnceLock};

/// A fixed-stream handle. Pointer mode always remains host.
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
        let mut cache = device
            .blas
            .lock()
            .unwrap_or_else(|error| error.into_inner());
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
        Ok(cache.insert(Arc::new(handle)).clone())
    }
    pub fn run(
        &self,
        handle: &Blas,
        d: &CudaDevice,
        x: &CudaTensor,
        y: &CudaTensor,
        spec: &Shape,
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
        let out = Buffer::zeros(d, len, x.dtype())?;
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
                            &1.,
                            a,
                            m,
                            b,
                            k,
                            &0.,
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
                            &1.,
                            a,
                            m,
                            stride_a,
                            b,
                            k,
                            stride_b,
                            &0.,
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
