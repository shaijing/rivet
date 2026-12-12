//! CUDA device handles, capabilities, allocation and synchronization.
use super::CudaComplexTensor;
use super::{Allocation, Buffer, CudaStorage, CudaTensor, checked_len, cuda_error};
use crate::{
    BackendOp, ComplexTensor, DType, Error, Layout, Result, Shape, Tensor, WithDType,
    backend::BackendDevice,
};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DeviceRepr};
use std::{
    fmt::Debug,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

#[path = "nvidia_runtime.rs"]
mod runtime;

#[derive(Debug, Default)]
pub(super) struct Counters {
    pub(super) eager: std::sync::OnceLock<Arc<cudarc::driver::CudaModule>>,
    pub(super) upload_bytes: AtomicUsize,
    pub(super) download_bytes: AtomicUsize,
    pub(super) copy_bytes: AtomicUsize,
    pub(super) kernels: AtomicUsize,
    pub(super) allocations: AtomicUsize,
    pub(super) live_bytes: AtomicUsize,
    pub(super) peak_bytes: AtomicUsize,
    pub(super) synchronizations: AtomicUsize,
}

/// Cumulative transfers and tensor allocation totals for a stream family.
/// Live/peak bytes count owned tensor storage, not allocator reservations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaStats {
    pub upload_bytes: usize,
    pub download_bytes: usize,
    pub copy_bytes: usize,
    pub kernels: usize,
    pub allocations: usize,
    pub live_bytes: usize,
    pub peak_bytes: usize,
    pub synchronizations: usize,
}

#[derive(Clone, Debug)]
pub struct CudaDevice {
    pub(super) stream: Arc<CudaStream>,
    runtime: Arc<cuda_core::Stream>,
    pub(super) counters: Arc<Counters>,
}

#[derive(Clone)]
pub struct CudaEvent {
    inner: Arc<runtime::Event>,
    counters: Arc<Counters>,
}

impl Debug for CudaEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaEvent").finish_non_exhaustive()
    }
}

impl CudaEvent {
    pub fn synchronize(&self) -> Result<()> {
        self.inner.synchronize().map_err(cuda_error)?;
        self.counters.synchronizations.fetch_add(1, Relaxed);
        Ok(())
    }
    pub fn is_complete(&self) -> Result<bool> {
        runtime::is_complete(&self.inner)
    }
}

impl CudaDevice {
    pub fn count() -> Result<usize> {
        runtime::count()
    }
    pub fn new(ordinal: usize) -> Result<Self> {
        if ordinal >= Self::count()? {
            return Err(Error::Cuda(format!(
                "invalid CUDA device ordinal {ordinal}"
            )));
        }
        Self::open(ordinal)
    }
    pub fn has_async_alloc(&self) -> bool {
        self.context().has_async_alloc()
    }
    /// Driver pool (used bytes, high-water mark) shared by the device.
    /// No synchronization or reset is implied by a query.
    pub fn pool_bytes(&self) -> Result<(u64, u64)> {
        use cudarc::driver::{result, sys::CUmemPool_attribute as Attr};
        let ctx = self.context();
        if !ctx.has_async_alloc() {
            return Err(Error::Cuda("CUDA memory pools are unavailable".into()));
        }
        ctx.bind_to_thread().map_err(cuda_error)?;
        let mut used = 0u64;
        let mut peak = 0u64;
        // SAFETY: the live context owns a valid device. The two documented
        // byte counters both expect a pointer to an unsigned 64-bit value.
        unsafe {
            let pool = result::device::get_mem_pool(ctx.cu_device()).map_err(cuda_error)?;
            result::mem_pool::get_attribute(
                pool,
                Attr::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&raw mut used).cast(),
            )
            .map_err(cuda_error)?;
            result::mem_pool::get_attribute(
                pool,
                Attr::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                (&raw mut peak).cast(),
            )
            .map_err(cuda_error)?;
        }
        Ok((used, peak))
    }
    pub fn same_context(&self, other: &Self) -> bool {
        self.context() == other.context()
    }
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        self.stream().context()
    }
    pub(crate) fn count_kernel(&self) {
        self.counters.kernels.fetch_add(1, Relaxed);
    }
    pub fn stats(&self) -> CudaStats {
        let c = &self.counters;
        CudaStats {
            upload_bytes: c.upload_bytes.load(Relaxed),
            download_bytes: c.download_bytes.load(Relaxed),
            copy_bytes: c.copy_bytes.load(Relaxed),
            allocations: c.allocations.load(Relaxed),
            live_bytes: c.live_bytes.load(Relaxed),
            peak_bytes: c.peak_bytes.load(Relaxed),
            kernels: c.kernels.load(Relaxed),
            synchronizations: c.synchronizations.load(Relaxed),
        }
    }
    pub fn record_event(&self) -> Result<CudaEvent> {
        Ok(CudaEvent {
            inner: Arc::new(self.record()?),
            counters: self.counters.clone(),
        })
    }
    pub fn synchronize(&self) -> Result<()> {
        self.sync_stream()?;
        self.counters.synchronizations.fetch_add(1, Relaxed);
        Ok(())
    }
    pub fn zeros(&self, shape: impl Into<Shape>, dtype: DType) -> Result<CudaTensor> {
        let shape = shape.into();
        let n = checked_len(&shape, dtype)?;
        let data = match dtype {
            DType::F32 => Buffer::F32(self.stream.alloc_zeros(n).map_err(cuda_error)?),
            DType::F64 => Buffer::F64(self.stream.alloc_zeros(n).map_err(cuda_error)?),
            _ => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_zeros",
                    dtype,
                });
            }
        };
        self.wrap(shape, data)
    }
    pub(crate) fn wrap(&self, shape: Shape, data: Buffer) -> Result<CudaTensor> {
        if data.stream().context() != self.context() {
            return Err(Error::DeviceMismatch);
        }
        if checked_len(&shape, data.dtype())? != data.len() {
            return Err(Error::Cuda(
                "CUDA buffer length disagrees with tensor shape".into(),
            ));
        }
        let c = &self.counters;
        let bytes = data.bytes();
        let live = c.live_bytes.fetch_add(bytes, Relaxed) + bytes;
        c.peak_bytes.fetch_max(live, Relaxed);
        c.allocations.fetch_add(1, Relaxed);
        Ok(CudaTensor {
            shape,
            device: self.clone(),
            allocation: Arc::new(Allocation {
                data,
                counters: c.clone(),
            }),
            #[cfg(feature = "autograd")]
            history: None,
        })
    }
    #[cfg(feature = "autograd")]
    pub(crate) fn upload_indices(&self, ids: &[u64]) -> Result<CudaSlice<u64>> {
        let buf = self.stream.clone_htod(ids).map_err(cuda_error)?;
        self.counters
            .upload_bytes
            .fetch_add(buf.num_bytes(), Relaxed);
        Ok(buf)
    }
    fn upload_raw<T: WithDType + DeviceRepr>(&self, t: &Tensor) -> Result<CudaSlice<T>> {
        t.with_cpu_storage_inner(|storage, layout| {
            let values = T::cpu_storage_ref_as_slice(storage)?;
            if let Some((start, end)) = layout.contiguous_offsets() {
                return self
                    .stream
                    .clone_htod(&values[start..end])
                    .map_err(cuda_error);
            }
            let dense = layout
                .strided_index()
                .map(|i| values[i])
                .collect::<Vec<_>>();
            self.stream.clone_htod(&dense).map_err(cuda_error)
        })
    }
    pub fn upload(&self, t: &Tensor) -> Result<CudaTensor> {
        checked_len(t.shape(), t.dtype())?;
        let data = match t.dtype() {
            DType::F32 => Buffer::F32(self.upload_raw(t)?),
            DType::F64 => Buffer::F64(self.upload_raw(t)?),
            dtype => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "cuda_upload",
                    dtype,
                });
            }
        };
        self.counters.upload_bytes.fetch_add(data.bytes(), Relaxed);
        self.wrap(t.shape().clone(), data)?.with_source(t)
    }
    pub fn upload_complex(&self, t: &ComplexTensor) -> Result<CudaComplexTensor> {
        CudaComplexTensor::from_packed(self.upload(t.packed())?)
    }
}

impl CudaDevice {
    #[cfg(feature = "autograd")]
    pub(crate) fn supports_derivative(&self, op: BackendOp, dtype: DType, _order: usize) -> bool {
        use BackendOp::*;
        matches!(dtype, DType::F32 | DType::F64)
            && self.supports(op, dtype)
            && !matches!(
                op,
                Floor
                    | Ceil
                    | Sign
                    | Trunc
                    | Round
                    | RoundTo
                    | ArgMin
                    | ArgMax
                    | Eq
                    | Ne
                    | Lt
                    | Le
                    | Gt
                    | Ge
            )
    }
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;
    fn supports(&self, op: BackendOp, dtype: DType) -> bool {
        use BackendOp::*;
        if matches!(dtype, DType::U8 | DType::I64) {
            return matches!(
                op,
                Copy | CopyTo
                    | CopyManyTo
                    | ToDevice
                    | Contiguous
                    | ForceContiguous
                    | Narrow
                    | Reshape
                    | View
                    | BroadcastAs
                    | Permute
                    | Transpose
                    | Squeeze
                    | Unsqueeze
            ) || (dtype == DType::U8 && op == Cast);
        }
        matches!(dtype, DType::F32 | DType::F64)
            && matches!(
                op,
                Exp | Log
                    | Log1p
                    | Expm1
                    | Sqrt
                    | Recip
                    | Rsqrt
                    | Minimum
                    | Maximum
                    | Min
                    | Max
                    | WhereCond
                    | SumDims
                    | MeanDims
                    | Add
                    | Sub
                    | Mul
                    | Div
                    | Neg
                    | Abs
                    | Floor
                    | Ceil
                    | Sign
                    | Trunc
                    | Round
                    | RoundTo
                    | ArgMin
                    | ArgMax
                    | Eq
                    | Ne
                    | Lt
                    | Le
                    | Gt
                    | Ge
                    | Square
                    | Affine
                    | AddScalar
                    | SubScalar
                    | MulScalar
                    | DivScalar
                    | Sum
                    | SumAll
                    | SumKeepdim
                    | Mean
                    | MeanAll
                    | MeanKeepdim
                    | Narrow
                    | Fold
                    | Unfold
                    | Dot
                    | Matmul
                    | BroadcastMatmul
                    | BroadcastAs
                    | BroadcastLeft
                    | BroadcastAdd
                    | BroadcastSub
                    | BroadcastMul
                    | BroadcastDiv
                    | Transpose
                    | Permute
                    | Reshape
                    | View
                    | Contiguous
                    | ForceContiguous
                    | Squeeze
                    | Unsqueeze
                    | Copy
                    | CopyTo
                    | CopyManyTo
                    | ToDevice
                    | Cast
            )
    }
    fn synchronize(&self) -> Result<()> {
        CudaDevice::synchronize(self)
    }
    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        self.zeros(shape, dtype).map(CudaStorage::from_buffer)
    }
    fn ones(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        let base = BackendDevice::zeros(self, &Shape::from(()), dtype)?;
        base.affine(&Layout::contiguous(()).broadcast_as(shape)?, 0., 1.)
    }
    fn storage_from_vec<T: WithDType>(&self, data: Vec<T>) -> Result<CudaStorage> {
        self.upload_storage(&T::into_cpu_storage(data)?, None)
    }
    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<CudaStorage> {
        self.upload_storage(&T::into_cpu_storage_iter(data.iter().copied())?, None)
    }
}
