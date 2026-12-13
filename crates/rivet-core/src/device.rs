use std::hash::{Hash, Hasher};

use crate::backend::{BackendDevice, BackendOp};
use crate::cpu_backend::{CpuDevice, buffer::AlignedBuffer};
use crate::dtype::{ExactOutput, IntoCpuStorageBuffer};
use crate::{DType, Result, Shape, Storage, WithDType};

/// Logical device locations, separate from backend runtime handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceLocation {
    Cpu,
    #[cfg(feature = "nvidia-cuda")]
    Cuda {
        ordinal: usize,
    },
}

#[derive(Debug, Clone, Default)]
pub enum Device {
    #[default]
    Cpu,
    #[cfg(feature = "nvidia-cuda")]
    Cuda(crate::CudaDevice),
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => write!(f, "cuda:{}", d.ordinal()),
        }
    }
}

impl std::str::FromStr for Device {
    type Err = crate::Error;
    fn from_str(name: &str) -> Result<Self> {
        if name == "cpu" {
            return Ok(Self::Cpu);
        }
        #[cfg(feature = "nvidia-cuda")]
        {
            if name == "cuda" {
                return Self::shared_cuda(0);
            }
            if let Some(id) = name.strip_prefix("cuda:")
                && id.bytes().all(|b| b.is_ascii_digit())
                && let Ok(ordinal) = id.parse()
            {
                return Self::shared_cuda(ordinal);
            }
        }
        Err(crate::Error::InvalidArgument {
            op: "device",
            reason: "unsupported device name",
        })
    }
}

impl PartialEq for Device {
    fn eq(&self, rhs: &Self) -> bool {
        self.same_device(rhs)
    }
}

impl Eq for Device {}

impl Hash for Device {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.location().hash(state);
    }
}

impl Device {
    #[cfg(feature = "nvidia-cuda")]
    pub fn cuda(ordinal: usize) -> Result<Self> {
        crate::CudaDevice::new(ordinal).map(Self::Cuda)
    }

    /// Resolve the process-wide stream and kernel cache for a CUDA ordinal.
    /// Explicit handles from `Device::cuda` and `CudaDevice::new` own independent streams.
    #[cfg(feature = "nvidia-cuda")]
    pub(crate) fn shared_cuda(ordinal: usize) -> Result<Self> {
        use std::{
            collections::HashMap,
            sync::{Mutex, OnceLock},
        };

        static DEVICES: OnceLock<Mutex<HashMap<usize, crate::CudaDevice>>> = OnceLock::new();
        let mut devices = DEVICES
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(device) = devices.get(&ordinal) {
            return Ok(Self::Cuda(device.clone()));
        }
        let device = crate::CudaDevice::new(ordinal)?;
        devices.insert(ordinal, device.clone());
        Ok(Self::Cuda(device))
    }

    pub fn is_cuda(&self) -> bool {
        !self.is_cpu()
    }

    pub fn location(&self) -> DeviceLocation {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => DeviceLocation::Cuda {
                ordinal: d.ordinal(),
            },
            Self::Cpu => DeviceLocation::Cpu,
        }
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }

    pub fn same_device(&self, rhs: &Self) -> bool {
        self.location() == rhs.location()
    }

    /// Query support for a data dtype. Shapes and auxiliary inputs are
    /// validated separately when the operation runs.
    pub fn supports(&self, op: BackendOp, dtype: DType) -> bool {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d.supports(op, dtype),
            Self::Cpu => CpuDevice.supports(op, dtype),
        }
    }

    /// Query executable derivative support separately from forward operations.
    #[cfg(feature = "autograd")]
    pub fn supports_backward(&self, op: BackendOp, dtype: DType) -> bool {
        self.supports_backward_order(op, dtype, 1)
    }

    /// Test reverse derivatives of a positive order. Higher orders refer to
    /// nested function transforms. Shapes and options are checked at use.
    #[cfg(feature = "autograd")]
    pub fn supports_backward_order(&self, op: BackendOp, dtype: DType, order: usize) -> bool {
        if order == 0 {
            return false;
        }
        use BackendOp::*;
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d.supports_derivative(op, dtype, order),
            Self::Cpu => {
                matches!(dtype, DType::F32 | DType::F64)
                    && matches!(
                        op,
                        Addbmm
                            | Addmm
                            | Addmv
                            | Addr
                            | Baddbmm
                            | BatchedAddmm
                            | BatchAddmv
                            | BatchMv
                            | BatchTriangularSolve
                            | BatchTriangularSolveVector
                            | Gram
                            | GramUpdate
                            | MatrixExp
                            | MatrixPower
                            | Qr
                            | Lu
                            | Lstsq
                            | Pinv
                            | Eigh
                            | Eig
                            | Eigvalsh
                            | Svd
                            | Svdvals
                            | Cholesky
                            | CholeskySolve
                            | MatrixCopy
                            | SymmetricRank1Update
                            | SymmetricRank2Update
                            | SymmetricRank2kUpdate
                            | SymmetricMatmul
                            | SymmetricMatmulWithSide
                            | SymmetricMv
                            | TriangularMatmul
                            | TriangularMatmulWithOptions
                            | TriangularMv
                            | SparseSolve
                            | Solve
                            | SolveWithOptions
                            | Inverse
                            | Det
                            | Slogdet
                            | TriangularSolve
                            | TriangularSolveWithOptions
                            | Outer
                            | Cov
                            | Cross
                            | Fold
                            | Fold2d
                            | Interpolate1d
                            | Interpolate2d
                            | UpsampleNearest1d
                            | UpsampleNearest2d
                            | UpsampleBilinear2d
                            | GridSample2d
                            | Scatter
                            | ScatterAdd
                            | IndexAdd
                            | SliceScatter
                            | SliceScatter0
                            | SliceAssign
                            | SliceFill
                            | SelectAssign
                            | AdvancedIndex
                            | GatherNd
                            | ScatterNd
                            | MaskSelect
                            | NanToNum
                            | NanMin
                            | NanMax
                            | NanSum
                            | NanMean
                            | MaskedSum
                            | MaskedMean
                            | Pad
                            | PadConstant
                            | PadWithZeros
                            | PadWithSame
                            | StackPadded
                            | PadSequence
                            | Min
                            | Max
                            | MinWithIndices
                            | MaxWithIndices
                            | Minimum
                            | Maximum
                            | Clamp
                            | ClampMin
                            | ClampMax
                            | Prod
                            | Var
                            | Std
                            | VarMean
                            | StdMean
                            | Norm
                            | NormL1
                            | VectorNorm
                            | Normalize
                            | CosineSimilarity
                            | Cumprod
                            | Cummin
                            | Cummax
                            | Median
                            | MedianWithIndices
                            | Quantile
                            | Percentile
                            | Sort
                            | SortWithIndices
                            | TopK
                            | TopKWithIndices
                            | Abs
                            | Affine
                            | Elu
                            | Powf
                            | Pow
                            | Powi
                            | Log1p
                            | Expm1
                            | Sqrt
                            | Recip
                            | Rsqrt
                            | Sigmoid
                            | Sin
                            | Cos
                            | Tan
                            | Asin
                            | Acos
                            | Atan
                            | Atan2
                            | Hypot
                            | Sinh
                            | Cosh
                            | Tanh
                            | Asinh
                            | Acosh
                            | Atanh
                            | Erf
                            | Erfc
                            | Erfinv
                            | Gamma
                            | Lgamma
                            | Digamma
                            | Polygamma
                            | LogNdtr
                            | Beta
                            | Betainc
                            | BesselJn
                            | BesselYn
                            | Zeta
                            | Deg2Rad
                            | Rad2Deg
                            | Silu
                            | Gelu
                            | GeluErf
                            | LeakyRelu
                            | Softplus
                            | LogSoftmax
                            | MaskedSoftmax
                            | Cumsum
                            | Flip
                            | Cat
                            | Stack
                            | Meshgrid
                            | CartesianGrid
                            | Diag
                            | Tril
                            | Triu
                            | BroadcastPow
                            | PowiScalar
                            | LogSumExp
                            | Chunk
                            | Split
                            | SplitWithSizes
                            | Repeat
                            | RepeatDim
                            | RepeatInterleave
                            | IterDim
                            | Roll
                            | RollDims
                            | Embedding
                            | Take
                            | MaskFill
                            | Trace
                            | RepeatInterleaveCounts
                            | LogSumExpDims
                            | LogSumExpKeepdim
                            | Einsum
                            | Tensordot
                            | TensordotAxes
                            | Conv1d
                            | Conv2d
                            | ConvTranspose1d
                            | ConvTranspose2d
                            | AvgPool2d
                            | MaxPool2d
                            | AdaptiveAvgPool2d
                            | AdaptiveMaxPool2d
                            | Fft
                            | Ifft
                            | FftComplex
                            | Rfft
                            | Irfft
                            | Stft
                            | Narrow
                            | Get
                            | GetOnDim
                            | Slice
                            | Unfold
                            | Diagonal
                            | Gather
                            | IndexSelect
                            | WhereCond
                            | Exp
                            | Log
                            | Relu
                            | Softmax
                            | LayerNorm
                            | RmsNorm
                            | Sub
                            | Div
                            | Neg
                            | AddScalar
                            | SubScalar
                            | MulScalar
                            | DivScalar
                            | RsubScalar
                            | RdivScalar
                            | BroadcastAdd
                            | BroadcastSub
                            | BroadcastMul
                            | BroadcastDiv
                            | BroadcastAs
                            | BroadcastLeft
                            | Expand
                            | SumDims
                            | SumKeepdim
                            | MeanDims
                            | MeanAll
                            | MeanKeepdim
                            | Reshape
                            | ReshapeInfer
                            | View
                            | ViewInfer
                            | Transpose
                            | Permute
                            | T
                            | Flatten
                            | FlattenAll
                            | FlattenFrom
                            | FlattenTo
                            | Squeeze
                            | SqueezeAll
                            | Unsqueeze
                            | Contiguous
                            | ForceContiguous
                            | CopyTo
                            | ToDevice
                            | BroadcastMatmul
                            | Add
                            | Mul
                            | Square
                            | SumAll
                            | Sum
                            | Mean
                            | Matmul
                            | Mv
                            | Dot
                            | Cast
                            | Copy
                            | CopyManyTo
                            | MoveDim
                            | MoveDims
                            | SwapDims
                            | SqueezeDims
                            | UnsqueezeDims
                    )
            }
        }
    }

    /// Waits for work submitted to this device. CPU is already synchronous.
    pub fn synchronize(&self) -> Result<()> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d.synchronize(),
            Self::Cpu => CpuDevice.synchronize(),
        }
    }

    /// Allocates backend storage through the logical device dispatch boundary.
    ///
    /// Tensor constructors should use these helpers instead of matching on a
    /// concrete backend and wrapping the result in `Storage` themselves. This
    /// keeps backend allocation and runtime dispatch in one place.
    pub(crate) fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => BackendDevice::zeros(d, shape, dtype).map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(CpuDevice.zeros(shape, dtype)?)),
        }
    }

    pub(crate) fn ones(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => BackendDevice::ones(d, shape, dtype).map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(CpuDevice.ones(shape, dtype)?)),
        }
    }

    pub(crate) fn storage_from_vec<T: WithDType>(&self, data: Vec<T>) -> Result<Storage> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d.storage_from_vec(data).map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(CpuDevice.storage_from_vec(data)?)),
        }
    }

    pub(crate) fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<Storage> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d.storage_from_slice(data).map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(CpuDevice.storage_from_slice(data)?)),
        }
    }

    pub(crate) fn storage_from_aligned_buffer<T: IntoCpuStorageBuffer>(
        &self,
        buffer: AlignedBuffer<T>,
    ) -> Result<Storage> {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d
                .upload_storage(crate::CpuStorage::from_aligned_buffer(buffer))
                .map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(
                crate::cpu_backend::CpuStorage::from_aligned_buffer(buffer),
            )),
        }
    }

    pub(crate) fn storage_from_exact_iter<T, I>(&self, data: I) -> Result<Storage>
    where
        T: WithDType,
        I: ExactSizeIterator<Item = T>,
    {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d
                .upload_storage(T::into_cpu_storage_iter(data)?)
                .map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(T::into_cpu_storage_iter(data)?)),
        }
    }

    pub(crate) fn storage_from_exact_try_iter<T, I>(&self, data: I) -> Result<Storage>
    where
        T: WithDType,
        I: ExactSizeIterator<Item = Result<T>>,
    {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d
                .upload_storage(T::try_into_cpu_storage_iter(data)?)
                .map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(T::try_into_cpu_storage_iter(data)?)),
        }
    }

    pub(crate) fn storage_from_exact_fn<T, F>(&self, len: usize, fill: F) -> Result<Storage>
    where
        T: WithDType,
        F: FnOnce(&mut dyn FnMut(T) -> Result<()>) -> Result<()>,
    {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d
                .upload_storage(T::into_cpu_storage_with(len, fill)?)
                .map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(T::into_cpu_storage_with(len, fill)?)),
        }
    }

    pub(crate) fn storage_from_exact_writer<T, F>(&self, len: usize, fill: F) -> Result<Storage>
    where
        T: WithDType,
        F: FnOnce(&mut ExactOutput<T>) -> Result<()>,
    {
        match self {
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(d) => d
                .upload_storage(T::into_cpu_storage_writer(len, fill)?)
                .map(Storage::Cuda),
            Self::Cpu => Ok(Storage::Cpu(T::into_cpu_storage_writer(len, fill)?)),
        }
    }
}

#[cfg(all(test, feature = "nvidia-cuda"))]
mod cuda_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn cuda_names_reuse_a_stream_across_threads() -> Result<()> {
        let Device::Cuda(default) = "cuda".parse::<Device>()? else {
            unreachable!()
        };
        let explicit_name = std::thread::spawn(|| "cuda:0".parse::<Device>())
            .join()
            .expect("CUDA device lookup thread panicked")?;
        let Device::Cuda(named) = explicit_name else {
            unreachable!()
        };
        assert!(Arc::ptr_eq(default.stream(), named.stream()));

        let Device::Cuda(independent) = Device::cuda(0)? else {
            unreachable!()
        };
        assert!(!Arc::ptr_eq(default.stream(), independent.stream()));
        Ok(())
    }
}
