//! CUDA device handles, capabilities, allocation and synchronization.
use super::CudaComplexTensor;
use super::{Allocation, Buffer, CudaStorage, CudaTensor, checked_len, cuda_error};
use crate::{
    BackendOp, ComplexTensor, DType, Error, Result, Shape, Tensor, WithDType,
    backend::BackendDevice,
};
use cuda_core::{Context, Stream};
use std::{
    fmt::Debug,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

#[path = "nvidia_runtime.rs"]
mod runtime;

#[derive(Debug, Default)]
pub(super) struct Counters {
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

#[derive(Debug)]
pub(super) struct ContextState {
    pub(super) context: Arc<Context>,
    pub(super) async_alloc: bool,
    pub(super) modules: super::module::ModuleCache,
}

#[derive(Clone, Debug)]
pub struct CudaDevice {
    pub(super) stream: Arc<Stream>,
    pub(super) state: Arc<ContextState>,
    pub(super) blas: Arc<Mutex<Option<Arc<super::gemm::Blas>>>>,
    pub(super) blas_device_scalars: Arc<Mutex<Option<Arc<super::gemm::Blas>>>>,
    pub(super) cudnn: Arc<Mutex<Option<super::cudnn::Handle>>>,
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
        self.state.async_alloc
    }
    /// Driver pool (used bytes, high-water mark) shared by the device.
    /// No synchronization or reset is implied by a query.
    pub fn pool_bytes(&self) -> Result<(u64, u64)> {
        if !self.has_async_alloc() {
            return Err(Error::Cuda("CUDA memory pools are unavailable".into()));
        }
        let pool = self.context().default_mem_pool().map_err(cuda_error)?;
        let stats = pool.mem_stats().map_err(cuda_error)?;
        Ok((stats.used_current, stats.used_high))
    }
    pub fn same_context(&self, other: &Self) -> bool {
        self.context() == other.context()
    }
    pub(crate) fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }
    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.state.context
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
        let data = Buffer::zeros(self, n, dtype)?;
        self.wrap(shape, data)
    }
    pub(crate) fn wrap(&self, shape: Shape, data: Buffer) -> Result<CudaTensor> {
        if data.context() != self.context() {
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
    pub(crate) fn upload_indices(&self, ids: Vec<u64>) -> Result<cuda_core::DeviceBuffer<u64>> {
        let buf = self.upload_host(Arc::new(ids), |data| Ok(data.as_slice()))?;
        self.counters
            .upload_bytes
            .fetch_add(buf.num_bytes(), Relaxed);
        Ok(buf)
    }
    pub fn upload(&self, t: &Tensor) -> Result<CudaTensor> {
        checked_len(t.shape(), t.dtype())?;
        self.upload_shared(t.storage_handle(), Some(t.layout()))?
            .raw(t.shape().clone())
            .with_source(t)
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
                Quantize
                    | QuantizeDynamic
                    | Histogram
                    | UniqueWithCounts
                    | Argwhere
                    | Nonzero
                    | Categorical
                    | Multinomial
                    | RandPerm
                    | IsNan
                    | IsInf
                    | IsFinite
                    | ContainsNan
                    | IsClose
                    | AllClose
                    | ToMask
                    | Remainder
                    | Fmod
                    | FloorDivide
                    | Eye
                    | Linspace
                    | Arange
                    | Rand
                    | Randn
                    | RandLike
                    | RandnLike
                    | Logspace
                    | TrilMask
                    | TriuMask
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
            )
    }
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;
    fn supports(&self, op: BackendOp, dtype: DType) -> bool {
        use BackendOp::*;
        if matches!(op, Conv1d | Conv2d | ConvTranspose1d | ConvTranspose2d) {
            return dtype.is_float();
        }
        if matches!(
            op,
            Dequantize | LogicalNot | LogicalAnd | LogicalOr | LogicalXor | Any | All
        ) {
            return dtype == DType::U8;
        }
        // Storage and views do not require a numeric compute kernel.
        if matches!(
            op,
            Copy | CopyTo
                | CopyManyTo
                | ToDevice
                | Contiguous
                | ForceContiguous
                | Get
                | GetOnDim
                | Chunk
                | Narrow
                | Unfold
                | Reshape
                | View
                | BroadcastAs
                | Permute
                | Transpose
                | Squeeze
                | Unsqueeze
                | Cast
                | BroadcastLeft
                | Flip
                | WhereCond
                | PadConstant
                | PadWithZeros
                | MaskFill
                | Cat
                | Expand
                | ReshapeInfer
                | ViewInfer
                | T
                | Flatten
                | FlattenAll
                | FlattenFrom
                | FlattenTo
                | Split
                | SplitWithSizes
                | MoveDim
                | MoveDims
                | SwapDims
                | SqueezeDims
                | UnsqueezeDims
                | IterDim
                | Slice
                | Repeat
                | RepeatDim
                | RepeatInterleave
                | Roll
                | RollDims
                | Full
                | FullLike
                | Stack
                | IsNan
                | IsInf
                | IsFinite
                | ContainsNan
                | NanToNum
                | RandPerm
                | Argwhere
                | Nonzero
                | SqueezeAll
                | Eye
                | Linspace
                | Arange
                | Meshgrid
                | CartesianGrid
                | Diagonal
                | Tril
                | Triu
                | TrilMask
                | TriuMask
                | SliceScatter
                | SliceScatter0
                | StackPadded
                | PadSequence
        ) {
            return true;
        }
        if matches!(
            op,
            Softmax
                | LogSoftmax
                | MaskedSoftmax
                | LogSumExp
                | LogSumExpDims
                | LogSumExpKeepdim
                | Rand
                | Randn
                | RandLike
                | RandnLike
                | Logspace
                | MaskedSum
                | MaskedMean
        ) {
            return dtype.is_float();
        }
        matches!(dtype, DType::F32 | DType::F64)
            && matches!(
                op,
                Exp | Log
                    | Log1p
                    | Var
                    | Std
                    | VarMean
                    | StdMean
                    | Prod
                    | Cross
                    | Cov
                    | LayerNorm
                    | RmsNorm
                    | IsClose
                    | AllClose
                    | ToMask
                    | Argsort
                    | Sort
                    | SortWithIndices
                    | TopK
                    | TopKWithIndices
                    | ArgTopK
                    | MinWithIndices
                    | MaxWithIndices
                    | Median
                    | MedianWithIndices
                    | Quantile
                    | Percentile
                    | NanSum
                    | NanMean
                    | NanMin
                    | NanMax
                    | BatchTriangularSolve
                    | BatchTriangularSolveVector
                    | Normalize
                    | VectorNorm
                    | CosineSimilarity
                    | SelectAssign
                    | Pad
                    | PadWithSame
                    | AdaptiveMaxPool2d
                    | AdaptiveAvgPool2d
                    | Interpolate1d
                    | Interpolate2d
                    | UpsampleNearest1d
                    | UpsampleNearest2d
                    | UpsampleBilinear2d
                    | Fold2d
                    | AvgPool2d
                    | MaxPool2d
                    | RepeatInterleaveCounts
                    | MaskSelect
                    | Cumsum
                    | Cumprod
                    | Cummin
                    | Cummax
                    | SliceAssign
                    | SliceFill
                    | GatherNd
                    | ScatterNd
                    | AdvancedIndex
                    | SparseSolve
                    | Categorical
                    | Multinomial
                    | Quantize
                    | QuantizeDynamic
                    | Histogram
                    | UniqueWithCounts
                    | Powi
                    | Digamma
                    | Polygamma
                    | LogNdtr
                    | Beta
                    | Betainc
                    | BesselJn
                    | BesselYn
                    | Zeta
                    | IndexSelect
                    | Gather
                    | Scatter
                    | ScatterAdd
                    | IndexAdd
                    | Embedding
                    | Take
                    | RsubScalar
                    | RdivScalar
                    | Clamp
                    | ClampMin
                    | ClampMax
                    | Tensordot
                    | TensordotAxes
                    | Einsum
                    | Trace
                    | Diag
                    | Sin
                    | Powf
                    | Pow
                    | BroadcastPow
                    | PowiScalar
                    | Elu
                    | Gelu
                    | GeluErf
                    | Atan2
                    | Hypot
                    | Remainder
                    | Fmod
                    | FloorDivide
                    | Erf
                    | Erfc
                    | Erfinv
                    | Gamma
                    | Lgamma
                    | Cos
                    | Tan
                    | Asin
                    | Acos
                    | Atan
                    | Sinh
                    | Cosh
                    | Tanh
                    | Asinh
                    | Acosh
                    | Atanh
                    | Sigmoid
                    | Relu
                    | LeakyRelu
                    | Softplus
                    | Silu
                    | Deg2Rad
                    | Rad2Deg
                    | Expm1
                    | Sqrt
                    | Recip
                    | Rsqrt
                    | Minimum
                    | Maximum
                    | Min
                    | Max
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
                    | Fold
                    | Dot
                    | Norm
                    | NormL1
                    | Matmul
                    | Mv
                    | Addmm
                    | Addmv
                    | Outer
                    | Addr
                    | Gram
                    | GramUpdate
                    | SymmetricRank1Update
                    | SymmetricRank2Update
                    | SymmetricRank2kUpdate
                    | Qr
                    | Lu
                    | Lstsq
                    | Pinv
                    | Eig
                    | GridSample2d
                    | Eigh
                    | Eigvalsh
                    | Svd
                    | Svdvals
                    | MatrixExp
                    | MatrixPower
                    | Cholesky
                    | CholeskySolve
                    | Solve
                    | SolveWithOptions
                    | Inverse
                    | Det
                    | Slogdet
                    | MatrixCopy
                    | SymmetricMatmul
                    | SymmetricMatmulWithSide
                    | SymmetricMv
                    | TriangularMatmul
                    | TriangularMatmulWithOptions
                    | TriangularMv
                    | TriangularSolve
                    | TriangularSolveWithOptions
                    | Fft
                    | FftComplex
                    | Ifft
                    | Rfft
                    | Irfft
                    | Stft
                    | Addbmm
                    | Baddbmm
                    | BatchedAddmm
                    | BatchMv
                    | BatchAddmv
                    | BroadcastMatmul
                    | BroadcastAdd
                    | BroadcastSub
                    | BroadcastMul
                    | BroadcastDiv
            )
    }
    fn synchronize(&self) -> Result<()> {
        CudaDevice::synchronize(self)
    }
    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        self.zeros(shape, dtype).map(CudaStorage::from_buffer)
    }
    fn ones(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        self.ones_storage(shape, dtype)
    }
    fn storage_from_vec<T: WithDType>(&self, data: Vec<T>) -> Result<CudaStorage> {
        self.upload_storage(T::into_cpu_storage(data)?)
    }
    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<CudaStorage> {
        self.upload_storage(T::into_cpu_storage_iter(data.iter().copied())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_context_shares_kernels_but_streams_own_blas_handles() -> Result<()> {
        let first = CudaDevice::new(0)?;
        let second = CudaDevice::new(0)?;
        let fork = first.fork()?;
        assert!(Arc::ptr_eq(&first.state, &second.state));
        assert!(Arc::ptr_eq(&first.state, &fork.state));
        assert!(!Arc::ptr_eq(first.stream(), second.stream()));
        assert!(!Arc::ptr_eq(first.stream(), fork.stream()));

        let shape = Shape::from(4);
        let first_ones = BackendDevice::ones(&first, &shape, DType::F32)?;
        let module = first
            .state
            .modules
            .loaded_module()
            .expect("ones loaded a module");
        let second_ones = BackendDevice::ones(&second, &shape, DType::F32)?;
        let shared = second.state.modules.loaded_module().expect("loaded module");
        assert!(Arc::ptr_eq(&module, &shared));
        drop((first_ones, second_ones));
        assert_eq!(first.stats().kernels, 1);
        assert_eq!(second.stats().kernels, 1);

        let blas = super::super::gemm::Plan::handle(&first)?;
        assert!(Arc::ptr_eq(
            &blas,
            &super::super::gemm::Plan::handle(&first.clone())?
        ));
        assert!(!Arc::ptr_eq(
            &blas,
            &super::super::gemm::Plan::handle(&second)?
        ));
        assert!(!Arc::ptr_eq(
            &blas,
            &super::super::gemm::Plan::handle(&fork)?
        ));
        Ok(())
    }
}
