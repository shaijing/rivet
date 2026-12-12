//! cuBLAS contracts dense matrices and equal batch prefixes. The generated
//! CUDA matrix kernel handles broadcasts, vector promotion and empty K.
use super::{Buffer, CudaDevice, CudaTensor, Error, Result, TensorSpec, cuda_error};
use cudarc::{
    cublas::{
        CudaBlas, Gemm, GemmConfig, StridedBatchedConfig,
        sys::{self, cublasOperation_t::CUBLAS_OP_N},
    },
    driver::{CudaSlice, DeviceRepr, ValidAsZeroBits},
};
use std::sync::{Arc, OnceLock};

pub(super) struct Plan {
    rows: i32,
    cols: i32,
    inner: i32,
    batch: i32,
}
impl Plan {
    pub fn for_operands(lhs: &TensorSpec, rhs: &TensorSpec) -> Option<Self> {
        let [a @ .., m, k] = lhs.shape.dims() else {
            return None;
        };
        let [b @ .., l, n] = rhs.shape.dims() else {
            return None;
        };
        if a != b || k != l || *k == 0 || *m == 0 || *n == 0 || lhs.shape.elem_count() == 0 {
            return None;
        }
        Some(Self {
            rows: (*m).try_into().ok()?,
            cols: (*n).try_into().ok()?,
            inner: (*k).try_into().ok()?,
            batch: a.iter().product::<usize>().try_into().ok()?,
        })
    }
    pub fn handle(device: &CudaDevice) -> Result<Arc<CudaBlas>> {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        // SAFETY: probe the library without retaining any symbol.
        if !*AVAILABLE.get_or_init(|| unsafe { sys::is_culib_present() }) {
            return Err(Error::Cuda("cuBLAS is unavailable".into()));
        }
        Ok(Arc::new(
            CudaBlas::new(device.stream().clone()).map_err(cuda_error)?,
        ))
    }
    fn product<T: DeviceRepr + ValidAsZeroBits + From<f32> + Copy>(
        &self,
        handle: &CudaBlas,
        d: &CudaDevice,
        x: &CudaSlice<T>,
        y: &CudaSlice<T>,
        len: usize,
    ) -> Result<CudaSlice<T>>
    where
        CudaBlas: Gemm<T>,
    {
        // View row-major X Y as column-major Yᵀ Xᵀ.
        let (m, n, k) = (self.cols, self.rows, self.inner);
        let gemm = GemmConfig {
            transa: CUBLAS_OP_N,
            transb: CUBLAS_OP_N,
            m,
            n,
            k,
            lda: m,
            ldb: k,
            ldc: m,
            alpha: 1f32.into(),
            beta: 0f32.into(),
        };
        let mut out = d.stream().alloc_zeros::<T>(len).map_err(cuda_error)?;
        let stride_a = i64::from(m) * i64::from(k);
        let stride_b = i64::from(n) * i64::from(k);
        let stride_c = i64::from(m) * i64::from(n);
        let extent = |s: i64| {
            s.checked_mul(self.batch.into())
                .and_then(|v| usize::try_from(v).ok())
        };
        if extent(stride_a) != Some(y.len())
            || extent(stride_b) != Some(x.len())
            || extent(stride_c) != Some(len)
        {
            return Err(Error::Cuda("invalid cuBLAS matrix extents".into()));
        }
        d.context().bind_to_thread().map_err(cuda_error)?;
        // SAFETY: all three dense buffer lengths are checked above. The
        // handle and the buffers share one stream, the output is fresh,
        // and each matrix's strides address only its own contiguous block.
        unsafe {
            if self.batch == 1 {
                handle.gemm(gemm, y, x, &mut out)
            } else {
                handle.gemm_strided_batched(
                    StridedBatchedConfig {
                        gemm,
                        batch_size: self.batch,
                        stride_a,
                        stride_b,
                        stride_c,
                    },
                    y,
                    x,
                    &mut out,
                )
            }
        }
        .map_err(cuda_error)?;
        Ok(out)
    }
    pub fn run(
        &self,
        handle: &CudaBlas,
        d: &CudaDevice,
        x: &CudaTensor,
        y: &CudaTensor,
        spec: &TensorSpec,
    ) -> Result<CudaTensor> {
        let len = spec.shape.elem_count();
        let data = match (x.buffer(), y.buffer()) {
            (Buffer::F32(a), Buffer::F32(b)) => Buffer::F32(self.product(handle, d, a, b, len)?),
            (Buffer::F64(a), Buffer::F64(b)) => Buffer::F64(self.product(handle, d, a, b, len)?),
            _ => return Err(Error::Cuda("cuBLAS operand types differ".into())),
        };
        d.count_kernel();
        d.wrap(spec.shape.clone(), data)
    }
}
