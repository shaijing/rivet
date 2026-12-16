use super::buffer::{AlignedBuffer, AlignedBufferBuilder};
use super::storage::CpuStorage;
use crate::OpId;
use crate::backend::{BackendDevice, BackendStorage};
use crate::{DType, Layout, Result, Shape};
use half::{bf16, f16};

#[derive(Clone, Debug, Default)]
pub struct CpuDevice;

static CPU_DEVICE: CpuDevice = CpuDevice;

impl BackendStorage for CpuStorage {
    type Device = CpuDevice;

    fn dtype(&self) -> DType {
        self.dtype()
    }

    fn device(&self) -> &Self::Device {
        &CPU_DEVICE
    }

    fn copy_to(&self, layout: &Layout, _target: &CpuDevice) -> Result<Self> {
        self.copy_logical(layout)
    }

    fn try_clone(&self, layout: &Layout) -> Result<Self> {
        crate::storage::validate_layout_for_storage(layout, self.len())?;
        Ok(match self {
            Self::U8(v) => Self::U8(v.try_clone()?),
            Self::U32(v) => Self::U32(v.try_clone()?),
            Self::I16(v) => Self::I16(v.try_clone()?),
            Self::I32(v) => Self::I32(v.try_clone()?),
            Self::I64(v) => Self::I64(v.try_clone()?),
            Self::BF16(v) => Self::BF16(v.try_clone()?),
            Self::F16(v) => Self::F16(v.try_clone()?),
            Self::F32(v) => Self::F32(v.try_clone()?),
            Self::F64(v) => Self::F64(v.try_clone()?),
        })
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        self.to_dtype(layout, dtype)
    }
}

fn filled<T: Copy>(value: T, count: usize) -> Result<AlignedBuffer<T>> {
    let mut builder = AlignedBufferBuilder::new(count)?;
    builder.extend_repeated(value, count)?;
    builder.finish()
}

impl BackendDevice for CpuDevice {
    type Storage = CpuStorage;

    fn supports(&self, op: OpId, dtype: DType) -> bool {
        use OpId::*;
        match op {
            Add | Sub | Mul | Div | Neg | Abs | Affine | Eq | Ne | Lt | Le | Gt | Ge | ArgMin
            | ArgMax | AddScalar | SubScalar | MulScalar | DivScalar | RdivScalar | RsubScalar
            | MinimumScalar | MaximumScalar | EqScalar | NeScalar | LtScalar | LeScalar
            | GtScalar | GeScalar | PowiScalar | RemainderScalar | FmodScalar
            | FloorDivideScalar | BroadcastAdd | BroadcastSub | BroadcastMul | BroadcastDiv
            | BroadcastMinimum | BroadcastMaximum => true,
            SumAll | SumKeepdim | MinAll | MinKeepdim | MaxAll | MaxKeepdim | MeanAll
            | MeanKeepdim | MeanDims | ArgMinKeepdim | ArgMaxKeepdim | ProdAll | ProdDims
            | ProdKeepdim | StdDims | StdKeepdim | StdMeanDims | StdWithCorrection | VarDims
            | VarKeepdim | VarMeanDims | VarWithCorrection => true,
            Zeros
            | Ones
            | ZerosLike
            | OnesLike
            | ArangeStep
            | Cat
            | Stack
            | StackPadded
            | Chunk
            | Repeat
            | RepeatInterleaveCounts
            | Flip
            | Unfold
            | Narrow
            | Slice
            | Get
            | GetOnDim => true,
            Squeeze | SqueezeAll | Unsqueeze | Transpose | Permute | T | BroadcastAs
            | BroadcastLeft | Expand | Flatten | FlattenAll | FlattenFrom | FlattenTo | View
            | ViewInfer | Reshape | ReshapeInfer | Contiguous | ForceContiguous => true,
            PadConstant | PadWithSame | PadWithZeros | SliceScatter0 | ArgsortLastDim
            | ToDevice | CopyTo | ToDType => true,
            BroadcastPow | BroadcastMatmul | Atan2Scalar | HypotScalar | LogSumExpDims
            | LogSumExpKeepdim | TensordotAxes => dtype.is_float(),
            BitwiseAndScalar
            | BitwiseOrScalar
            | BitwiseXorScalar
            | BitwiseLeftShiftScalar
            | BitwiseRightShiftScalar
            | OneHotAs => dtype.is_int(),
            AnyDim | AllDim => dtype == DType::U8,
            Addmm
            | Addmv
            | Addr
            | Gram
            | SymmetricMatmul
            | SymmetricMv
            | TriangularSolve
            | Axpy
            | Scale
            | SymmetricRank1Update
            | SymmetricRank2Update
            | GramUpdate
            | SymmetricRank2kUpdate
            | Baddbmm
            | Addbmm => matches!(dtype, DType::F32 | DType::F64),
            SymmetricMatmulWithSide
            | TriangularMatmul
            | TriangularMatmulWithOptions
            | TriangularMv
            | TriangularSolveWithOptions
            | MatrixCopy
            | ArgMaxAbs
            | Axpby
            | CopyFrom
            | Rotate
            | Swap
            | BatchMv
            | BatchAddmv
            | BatchTriangularSolve
            | BatchTriangularSolveVector => matches!(dtype, DType::F32 | DType::F64),
            Diagonal | Diag | Trace | Tril | Triu | TrilMask | TriuMask | Cross | MaxPool2d
            | AdaptiveMaxPool2d | Interpolate1d | Interpolate2d | UpsampleNearest1d
            | UpsampleNearest2d | Fold | Fold2d | ToMask | CopyManyTo => true,
            VectorNorm | Normalize | CosineSimilarity | Cov | Tensordot | Einsum | LayerNorm
            | RmsNorm | AvgPool2d | AdaptiveAvgPool2d | UpsampleBilinear2d | GridSample2d
            | Conv1d | Conv2d | ConvTranspose1d | ConvTranspose2d | Quantize | QuantizeDynamic => {
                dtype.is_float()
            }
            Fft | FftComplex | Ifft | Rfft | Irfft | Stft => {
                matches!(dtype, DType::F32 | DType::F64)
            }
            Dequantize => dtype == DType::U8,
            Rand | Randn | RandLike | RandnLike | Logspace | Softmax | LogSoftmax
            | MaskedSoftmax | Sigmoid | Sin | Cos | Tan | Asin | Acos | Atan | Atan2 | Sinh
            | Cosh | Tanh | Asinh | Acosh | Atanh | Hypot | Erf | Deg2Rad | Rad2Deg | Silu
            | Gelu | GeluErf | LeakyRelu | Softplus => dtype.is_float(),
            RandInt | LengthsToMask | BinCount | BitwiseAnd | BitwiseOr | BitwiseXor
            | BitwiseNot | BitwiseLeftShift | BitwiseRightShift => dtype.is_int(),
            Argsort | Sort | SortWithIndices | TopK | TopKWithIndices | ArgTopK
            | MinWithIndices | MaxWithIndices | Median | MedianWithIndices | Quantile
            | Percentile | NanMin | NanMax | NanSum | NanMean | Split | SplitWithSizes
            | MoveDim | MoveDims | SwapDims | SqueezeDims | UnsqueezeDims | SliceAssign
            | SliceFill | Take | GatherNd | ScatterNd | SelectAssign | RepeatDim
            | RepeatInterleave | IterDim | Roll | RollDims | AdvancedIndex | FullLike | Eye
            | Linspace | Meshgrid | CartesianGrid | RandPerm | PadSequence | MaskedSum
            | MaskedMean | Histogram | UniqueWithCounts | Categorical | Multinomial | Relu
            | Remainder | Fmod | FloorDivide | Powi => true,
            Matmul | LogSumExp | Exp | Log | Log1p | Expm1 | Sqrt | Recip | Rsqrt | Norm | Dot
            | Mv | Pow | Powf | Elu => dtype.is_float(),
            NormL1 | Outer => matches!(dtype, DType::F32 | DType::F64),
            LogicalNot | LogicalAnd | LogicalOr | LogicalXor | Any | All => dtype == DType::U8,
            OneHot | OneHotFill => dtype.is_int(),
            Copy | Cast | IndexSelect | Sum | MaskFill | Pad | Full | Arange | Gather | Scatter
            | ScatterAdd | IndexAdd | SliceScatter | Embedding | WhereCond | Minimum | Maximum
            | Clamp | ClampMin | ClampMax | Square | Floor | Ceil | Round | RoundTo | Trunc
            | Sign | IsNan | IsInf | IsFinite | ContainsNan | MaskSelect | Argwhere | Nonzero
            | NanToNum | IsClose | AllClose | Mean | Min | Max | Var | Std | VarMean | StdMean
            | Prod | Cumsum | Cumprod | Cummin | Cummax => true,
        }
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let count = shape.checked_elem_count()?;
        Ok(match dtype {
            DType::U8 => CpuStorage::U8(filled(0, count)?),
            DType::U32 => CpuStorage::U32(filled(0, count)?),
            DType::I16 => CpuStorage::I16(filled(0, count)?),
            DType::I32 => CpuStorage::I32(filled(0, count)?),
            DType::I64 => CpuStorage::I64(filled(0, count)?),
            DType::BF16 => CpuStorage::BF16(filled(bf16::from_f32(0.0), count)?),
            DType::F16 => CpuStorage::F16(filled(f16::from_f32(0.0), count)?),
            DType::F32 => CpuStorage::F32(filled(0.0, count)?),
            DType::F64 => CpuStorage::F64(filled(0.0, count)?),
        })
    }

    fn ones(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let count = shape.checked_elem_count()?;
        Ok(match dtype {
            DType::U8 => CpuStorage::U8(filled(1, count)?),
            DType::U32 => CpuStorage::U32(filled(1, count)?),
            DType::I16 => CpuStorage::I16(filled(1, count)?),
            DType::I32 => CpuStorage::I32(filled(1, count)?),
            DType::I64 => CpuStorage::I64(filled(1, count)?),
            DType::BF16 => CpuStorage::BF16(filled(bf16::from_f32(1.0), count)?),
            DType::F16 => CpuStorage::F16(filled(f16::from_f32(1.0), count)?),
            DType::F32 => CpuStorage::F32(filled(1.0, count)?),
            DType::F64 => CpuStorage::F64(filled(1.0, count)?),
        })
    }

    fn storage_from_vec<T: crate::WithDType>(&self, data: Vec<T>) -> Result<Self::Storage> {
        T::into_cpu_storage(data)
    }

    fn storage_from_slice<T: crate::WithDType>(&self, data: &[T]) -> Result<Self::Storage> {
        T::into_cpu_storage(data.to_vec())
    }
}
