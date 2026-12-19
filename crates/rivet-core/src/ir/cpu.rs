//! CPU custom-call allowlist shared by export and the FFI receiver.
//! Views and transfers keep their existing metadata paths outside JIT.
use crate::OpId;
pub(crate) const CPU_KERNEL: &str = "rivet_cpu_kernel_v1";
// Keep floating-point graphs on their existing StableHLO paths. Integer
// division, powers, casts and statistics need native rounding and error handling.
fn integer_kernel(id: OpId) -> bool {
    use OpId::*;
    matches!(
        id,
        Div | DivScalar
            | BroadcastDiv
            | RdivScalar
            | Remainder
            | RemainderScalar
            | Fmod
            | FmodScalar
            | FloorDivide
            | FloorDivideScalar
            | Powi
            | Affine
            | Mean
            | MeanAll
            | MeanDims
            | MeanKeepdim
            | Var
            | VarDims
            | VarKeepdim
            | VarWithCorrection
            | VarMean
            | VarMeanDims
            | Std
            | StdDims
            | StdKeepdim
            | StdWithCorrection
            | StdMean
            | StdMeanDims
    )
}

pub(crate) fn cpu_kernel(id: OpId, dtype: crate::DType) -> bool {
    native_kernel(id) || (dtype.is_int() && integer_kernel(id))
}

// These eager operations have stricter rounding, signed-zero or domain
// contracts than the corresponding StableHLO instructions.
pub(crate) fn precise_kernel(id: OpId) -> bool {
    use OpId::*;
    matches!(
        id,
        Minimum
            | MinimumScalar
            | BroadcastMinimum
            | Maximum
            | MaximumScalar
            | BroadcastMaximum
            | Silu
            | Gelu
            | GeluErf
            | Powi
            | Cumsum
            | Dot
            | Norm
            | Var
            | VarDims
            | VarKeepdim
            | VarWithCorrection
            | VarMean
            | VarMeanDims
            | Std
            | StdDims
            | StdKeepdim
            | StdWithCorrection
            | StdMean
            | StdMeanDims
    )
}

fn native_kernel(id: OpId) -> bool {
    use OpId::*;
    matches!(
        id,
        RngRand
            | RngRandn
            | RngRandint
            | RngRandperm
            | RngMultinomial
            | SliceAssign
            | SliceFill
            | Take
            | GatherNd
            | ScatterNd
            | SelectAssign
            | AdvancedIndex
            | RepeatInterleaveCounts
            | Tensordot
            | Einsum
            | LayerNorm
            | RmsNorm
            | TensordotAxes
            | Histogram
            | UniqueWithCounts
            | BinCount
            | RoundTo
            | CartesianGrid
            | IndexSelect
            | Gather
            | Scatter
            | ScatterAdd
            | IndexAdd
            | SliceScatter
            | Embedding
            | SliceScatter0
            | NormL1
            | Addmm
            | Addmv
            | Addr
            | Gram
            | SymmetricMatmul
            | SymmetricMv
            | SymmetricRank1Update
            | SymmetricRank2Update
            | GramUpdate
            | SymmetricRank2kUpdate
            | Baddbmm
            | Addbmm
            | SymmetricMatmulWithSide
            | TriangularMatmul
            | TriangularMatmulWithOptions
            | TriangularMv
            | MatrixCopy
            | BatchMv
            | BatchAddmv
            | Solve
            | Inv
            | Det
            | Diag
            | Trace
            | Cross
            | VectorNorm
            | Normalize
            | CosineSimilarity
            | Cov
            | OneHot
            | OneHotFill
            | MaskSelect
            | Argwhere
            | Nonzero
            | NanToNum
            | IsClose
            | OneHotAs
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
            | NanMin
            | NanMax
            | NanSum
            | NanMean
            | ArgsortLastDim
            | Pad
            | StackPadded
            | PadConstant
            | PadWithSame
            | Quantize
            | QuantizeDynamic
            | Dequantize
            | PadSequence
            | MaskedSum
            | MaskedMean
            | LengthsToMask
            | MaxPool2d
            | AdaptiveMaxPool2d
            | Interpolate1d
            | Interpolate2d
            | UpsampleNearest1d
            | UpsampleNearest2d
            | Fold
            | Fold2d
            | AvgPool2d
            | AdaptiveAvgPool2d
            | UpsampleBilinear2d
            | GridSample2d
            | Conv1d
            | Conv2d
            | ConvTranspose1d
            | ConvTranspose2d
            | Fft
            | FftComplex
            | Ifft
            | Rfft
            | Irfft
            | Stft
            | Diagonal
    )
}
pub(crate) fn cpu_extension(id: OpId) -> bool {
    use OpId::*;
    native_kernel(id)
        || integer_kernel(id)
        || matches!(
            id,
            Neg | Abs
                | Ceil
                | Floor
                | Round
                | Trunc
                | Sign
                | Relu
                | WhereCond
                | PowiScalar
                | LogicalNot
                | LogicalAnd
                | LogicalOr
                | LogicalXor
                | Any
                | All
                | AnyDim
                | AllDim
                | IsNan
                | IsInf
                | IsFinite
                | ToMask
                | MaskFill
                | Repeat
                | RepeatDim
                | RepeatInterleave
                | Roll
                | RollDims
                | Outer
                | Slice
                | Unfold
                | Cat
                | Stack
                | Split
                | SplitWithSizes
                | Chunk
                | CopyManyTo
                | CopyTo
                | ToDevice
                | Flip
                | Get
                | GetOnDim
                | SwapDims
                | SqueezeAll
                | SqueezeDims
                | UnsqueezeDims
                | Meshgrid
                | Clamp
                | ClampMin
                | ClampMax
                | RsubScalar
                | MoveDim
                | MoveDims
        )
}
