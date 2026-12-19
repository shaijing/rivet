//! CPU custom-call allowlist shared by export and the FFI receiver.
//! Views and transfers keep their existing metadata paths outside JIT.
use crate::OpId;
pub(crate) const CPU_KERNEL: &str = "rivet_cpu_kernel_v1";
// Keep floating-point graphs on their existing StableHLO paths. Integer
// division, powers, rounding and statistics need native rounding and error handling.
fn integer_kernel(id: OpId) -> bool {
    use OpId::*;
    matches!(
        id,
        Div | DivScalar
            | IsClose
            | NanMean
            | MaskedMean
            | RoundTo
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
    custom_call_required(id) || (dtype.is_int() && integer_kernel(id))
}

// These eager operations have stricter rounding, signed-zero or domain
// contracts than the corresponding StableHLO instructions.
pub(crate) fn precise_kernel(id: OpId) -> bool {
    use OpId::*;
    matches!(
        id,
        Powi | Var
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

fn custom_call_required(id: OpId) -> bool {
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
            | Einsum
            | Histogram
            | UniqueWithCounts
            | BinCount
            | IndexSelect
            | Gather
            | Scatter
            | ScatterAdd
            | IndexAdd
            | Embedding
            | SymmetricMatmul
            | SymmetricMv
            | SymmetricRank1Update
            | SymmetricRank2Update
            | GramUpdate
            | SymmetricRank2kUpdate
            | SymmetricMatmulWithSide
            | TriangularMatmul
            | TriangularMatmulWithOptions
            | TriangularMv
            | Solve
            | Inv
            | Det
            | Cov
            | OneHot
            | OneHotFill
            | MaskSelect
            | Argwhere
            | Nonzero
            | OneHotAs
            | Argsort
            | Sort
            | SortWithIndices
            | TopK
            | TopKWithIndices
            | ArgTopK
            | Median
            | MedianWithIndices
            | Quantile
            | Percentile
            | ArgsortLastDim
            | StackPadded
            | Quantize
            | QuantizeDynamic
            | Dequantize
            | PadSequence
            | LengthsToMask
            | AdaptiveMaxPool2d
            | Interpolate1d
            | Interpolate2d
            | UpsampleNearest1d
            | UpsampleNearest2d
            | Fold
            | Fold2d
            | AdaptiveAvgPool2d
            | UpsampleBilinear2d
            | GridSample2d
    )
}
pub(crate) fn cpu_extension(id: OpId) -> bool {
    use OpId::*;
    custom_call_required(id)
        || integer_kernel(id)
        || matches!(
            id,
            Conv1d
                | Conv2d
                | ConvTranspose1d
                | ConvTranspose2d
                | Pad
                | PadConstant
                | PadWithSame
                | Tensordot
                | TensordotAxes
                | NormL1
                | Gram
                | Addmm
                | Addmv
                | Addr
                | Baddbmm
                | Addbmm
                | MatrixCopy
                | BatchMv
                | BatchAddmv
                | Fft
                | FftComplex
                | Ifft
                | Rfft
                | Irfft
                | NanToNum
                | NanSum
                | NanMin
                | NanMax
                | MaskedSum
                | MinWithIndices
                | MaxWithIndices
                | LayerNorm
                | RmsNorm
                | VectorNorm
                | Normalize
                | CosineSimilarity
                | CartesianGrid
                | Diagonal
                | Diag
                | Trace
                | Cross
                | SliceScatter
                | SliceScatter0
                | MaxPool2d
                | AvgPool2d
                | Stft
                | Neg
                | Abs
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

#[test]
fn floating_point_eager_ops_use_stablehlo() {
    use OpId::*;
    for id in [
        Conv2d,
        ConvTranspose1d,
        Pad,
        MaxPool2d,
        Addmm,
        Tensordot,
        Fft,
        Stft,
        LayerNorm,
        Normalize,
        MaskedMean,
        NanMean,
        RoundTo,
        Gelu,
        Silu,
        Dot,
        Cumsum,
        Norm,
        Clamp,
    ] {
        assert!(
            !cpu_kernel(id, crate::DType::F32) && !precise_kernel(id),
            "{id}"
        );
    }
}
