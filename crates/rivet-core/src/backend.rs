//! Device capabilities describe dtype support, independent of input shapes.
//! Storage owns the allocation. A transfer reads only logical elements in
//! row-major order and produces independent storage on the destination.

use crate::{DType, Error, Layout, Result, Shape, WithDType};

// Keep the Rust variants and the names used by Python in one registry.
macro_rules! backend_ops {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        /// Operations with a device-level capability query. The dtype refers
        /// to the data operand, or the input labels for one-hot encoding.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum BackendOp { $($variant),+ }

        impl BackendOp {
            /// Device operation catalogue in stable declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];
            pub const fn name(self) -> &'static str {
                match self { $(Self::$variant => $name,)+ }
            }
        }

        impl std::str::FromStr for BackendOp {
            type Err = Error;

            fn from_str(name: &str) -> Result<Self> {
                match name {
                    $($name => Ok(Self::$variant),)+
                    _ => Err(Error::UnknownBackendOp(name.to_owned())),
                }
            }
        }
    };
}

backend_ops! {
    Abs => "abs",
    Affine => "affine",
    Cat => "cat",
    Stack => "stack",
    TensordotAxes => "tensordot_axes",
    BroadcastPow => "broadcast_pow",
    PowiScalar => "powi_scalar",
    Chunk => "chunk",
    Repeat => "repeat",
    RepeatInterleaveCounts => "repeat_interleave_counts",
    LogSumExpDims => "log_sum_exp_dims",
    LogSumExpKeepdim => "log_sum_exp_keepdim",
    Narrow => "narrow",
    Get => "get",
    GetOnDim => "get_on_dim",
    Slice => "slice",
    Unfold => "unfold",
    Flip => "flip",
    Add => "add",
    Sub => "sub",
    Div => "div",
    Neg => "neg",
    AddScalar => "add_scalar",
    SubScalar => "sub_scalar",
    MulScalar => "mul_scalar",
    DivScalar => "div_scalar",
    RsubScalar => "rsub_scalar",
    RdivScalar => "rdiv_scalar",
    BroadcastAdd => "broadcast_add",
    BroadcastSub => "broadcast_sub",
    BroadcastMul => "broadcast_mul",
    BroadcastDiv => "broadcast_div",
    BroadcastAs => "broadcast_as",
    BroadcastLeft => "broadcast_left",
    Expand => "expand",
    SumDims => "sum_dims",
    SumKeepdim => "sum_keepdim",
    MeanDims => "mean_dims",
    MeanAll => "mean_all",
    MeanKeepdim => "mean_keepdim",
    Reshape => "reshape",
    ReshapeInfer => "reshape_infer",
    View => "view",
    ViewInfer => "view_infer",
    Transpose => "transpose",
    Permute => "permute",
    T => "t",
    Flatten => "flatten",
    FlattenAll => "flatten_all",
    FlattenFrom => "flatten_from",
    FlattenTo => "flatten_to",
    Squeeze => "squeeze",
    SqueezeAll => "squeeze_all",
    Unsqueeze => "unsqueeze",
    Contiguous => "contiguous",
    ForceContiguous => "force_contiguous",
    CopyTo => "copy_to",
    ToDevice => "to_device",
    BroadcastMatmul => "broadcast_matmul",
    Mul => "mul",
    SumAll => "sum_all",
    Matmul => "matmul",
    LogSumExp => "log_sum_exp",
    Exp => "exp",
    Log => "log",
    Log1p => "log1p",
    Expm1 => "expm1",
    Sqrt => "sqrt",
    Recip => "recip",
    Rsqrt => "rsqrt",
    Norm => "norm",
    Dot => "dot",
    Mv => "mv",
    Pow => "pow",
    Powf => "powf",
    Elu => "elu",
    NormL1 => "norm_l1",
    Outer => "outer",
    Addbmm => "addbmm",
    Addmm => "addmm",
    Addmv => "addmv",
    Addr => "addr",
    Baddbmm => "baddbmm",
    BatchedAddmm => "batched_addmm",
    BatchAddmv => "batch_addmv",
    BatchMv => "batch_mv",
    BatchTriangularSolve => "batch_triangular_solve",
    BatchTriangularSolveVector => "batch_triangular_solve_vector",
    Gram => "gram",
    GramUpdate => "gram_update",
    MatrixCopy => "matrix_copy",
    SymmetricRank1Update => "symmetric_rank1_update",
    SymmetricRank2Update => "symmetric_rank2_update",
    SymmetricRank2kUpdate => "symmetric_rank2k_update",
    SymmetricMatmul => "symmetric_matmul",
    SymmetricMatmulWithSide => "symmetric_matmul_with_side",
    SymmetricMv => "symmetric_mv",
    TriangularMatmul => "triangular_matmul",
    TriangularMatmulWithOptions => "triangular_matmul_with_options",
    TriangularMv => "triangular_mv",
    TriangularSolve => "triangular_solve",
    TriangularSolveWithOptions => "triangular_solve_with_options",
    LogicalNot => "logical_not",
    LogicalAnd => "logical_and",
    LogicalOr => "logical_or",
    LogicalXor => "logical_xor",
    Any => "any",
    All => "all",
    OneHot => "one_hot",
    OneHotFill => "one_hot_fill",
    Copy => "copy",
    Cast => "cast",
    IndexSelect => "index_select",
    Sum => "sum",
    MaskFill => "mask_fill",
    Pad => "pad",
    PadConstant => "pad_constant",
    PadWithZeros => "pad_with_zeros",
    PadWithSame => "pad_with_same",
    StackPadded => "stack_padded",
    SliceScatter0 => "slice_scatter0",
    Full => "full",
    Arange => "arange",
    Gather => "gather",
    Scatter => "scatter",
    ScatterAdd => "scatter_add",
    IndexAdd => "index_add",
    SliceScatter => "slice_scatter",
    Embedding => "embedding",
    WhereCond => "where_cond",
    Minimum => "minimum",
    Maximum => "maximum",
    Clamp => "clamp",
    ClampMin => "clamp_min",
    ClampMax => "clamp_max",
    Square => "square",
    Floor => "floor",
    Ceil => "ceil",
    Round => "round",
    RoundTo => "round_to",
    Trunc => "trunc",
    Sign => "sign",
    IsNan => "is_nan",
    IsInf => "is_inf",
    IsFinite => "is_finite",
    ContainsNan => "contains_nan",
    MaskSelect => "mask_select",
    Argwhere => "argwhere",
    Nonzero => "nonzero",
    NanToNum => "nan_to_num",
    IsClose => "is_close",
    AllClose => "all_close",
    Mean => "mean",
    Min => "min",
    Max => "max",
    Var => "var",
    Std => "std",
    VarMean => "var_mean",
    StdMean => "std_mean",
    Prod => "prod",
    Cumsum => "cumsum",
    Cumprod => "cumprod",
    Cummin => "cummin",
    Cummax => "cummax",
    Argsort => "argsort",
    Sort => "sort",
    SortWithIndices => "sort_with_indices",
    TopK => "topk",
    TopKWithIndices => "topk_with_indices",
    ArgTopK => "argtopk",
    MinWithIndices => "min_with_indices",
    MaxWithIndices => "max_with_indices",
    Median => "median",
    MedianWithIndices => "median_with_indices",
    Quantile => "quantile",
    Percentile => "percentile",
    NanMin => "nan_min",
    NanMax => "nan_max",
    NanSum => "nan_sum",
    NanMean => "nan_mean",
    Split => "split",
    SplitWithSizes => "split_with_sizes",
    MoveDim => "movedim",
    MoveDims => "movedims",
    SwapDims => "swap_dims",
    SqueezeDims => "squeeze_dims",
    UnsqueezeDims => "unsqueeze_dims",
    SliceAssign => "slice_assign",
    SliceFill => "slice_fill",
    Take => "take",
    GatherNd => "gather_nd",
    ScatterNd => "scatter_nd",
    SelectAssign => "select_assign",
    RepeatDim => "repeat_dim",
    RepeatInterleave => "repeat_interleave",
    IterDim => "iter_dim",
    Roll => "roll",
    RollDims => "roll_dims",
    AdvancedIndex => "advanced_index",
    FullLike => "full_like",
    Eye => "eye",
    Linspace => "linspace",
    Meshgrid => "meshgrid",
    CartesianGrid => "cartesian_grid",
    RandPerm => "randperm",
    PadSequence => "pad_sequence",
    MaskedSum => "masked_sum",
    MaskedMean => "masked_mean",
    Histogram => "histogram",
    UniqueWithCounts => "unique_with_counts",
    Categorical => "categorical",
    Multinomial => "multinomial",
    Relu => "relu",
    Remainder => "remainder",
    Fmod => "fmod",
    FloorDivide => "floor_divide",
    Powi => "powi",
    RandInt => "randint",
    LengthsToMask => "lengths_to_mask",
    BinCount => "bincount",
    BitwiseAnd => "bitwise_and",
    BitwiseOr => "bitwise_or",
    BitwiseXor => "bitwise_xor",
    BitwiseNot => "bitwise_not",
    BitwiseLeftShift => "bitwise_left_shift",
    BitwiseRightShift => "bitwise_right_shift",
    Rand => "rand",
    Randn => "randn",
    RandLike => "rand_like",
    RandnLike => "randn_like",
    Logspace => "logspace",
    Softmax => "softmax",
    LogSoftmax => "log_softmax",
    MaskedSoftmax => "masked_softmax",
    Sigmoid => "sigmoid",
    Sin => "sin",
    Cos => "cos",
    Tan => "tan",
    Asin => "asin",
    Acos => "acos",
    Atan => "atan",
    Atan2 => "atan2",
    Sinh => "sinh",
    Cosh => "cosh",
    Tanh => "tanh",
    Asinh => "asinh",
    Acosh => "acosh",
    Atanh => "atanh",
    Hypot => "hypot",
    Erf => "erf",
    Deg2Rad => "deg2rad",
    Rad2Deg => "rad2deg",
    Silu => "silu",
    Gelu => "gelu",
    GeluErf => "gelu_erf",
    LeakyRelu => "leaky_relu",
    Softplus => "softplus",
    Diagonal => "diagonal",
    Diag => "diag",
    Trace => "trace",
    Tril => "tril",
    Triu => "triu",
    TrilMask => "tril_mask",
    TriuMask => "triu_mask",
    Cross => "cross",
    MaxPool2d => "max_pool2d",
    AdaptiveMaxPool2d => "adaptive_max_pool2d",
    Interpolate1d => "interpolate1d",
    Interpolate2d => "interpolate2d",
    UpsampleNearest1d => "upsample_nearest1d",
    UpsampleNearest2d => "upsample_nearest2d",
    Fold => "fold",
    Fold2d => "fold2d",
    ToMask => "to_mask",
    CopyManyTo => "copy_many_to",
    VectorNorm => "vector_norm",
    Normalize => "normalize",
    CosineSimilarity => "cosine_similarity",
    Cov => "cov",
    Tensordot => "tensordot",
    Einsum => "einsum",
    LayerNorm => "layer_norm",
    RmsNorm => "rms_norm",
    AvgPool2d => "avg_pool2d",
    AdaptiveAvgPool2d => "adaptive_avg_pool2d",
    UpsampleBilinear2d => "upsample_bilinear2d",
    GridSample2d => "grid_sample_2d",
    Conv1d => "conv1d",
    Conv2d => "conv2d",
    ConvTranspose1d => "conv_transpose1d",
    ConvTranspose2d => "conv_transpose2d",
    Quantize => "quantize",
    QuantizeDynamic => "quantize_dynamic",
    Fft => "fft",
    FftComplex => "fft_complex",
    Ifft => "ifft",
    Rfft => "rfft",
    Irfft => "irfft",
    Stft => "stft",
    Dequantize => "dequantize",
}

/// Backend-owned allocations and layout-aware storage operations.
pub trait BackendStorage: Send + Sync + Sized + 'static {
    type Device: BackendDevice<Storage = Self>;

    fn dtype(&self) -> DType;

    fn device(&self) -> &Self::Device;

    fn try_clone(&self, layout: &Layout) -> Result<Self>;

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self>;

    /// Copy a logical view between devices of this backend. A backend must
    /// explicitly opt in, even if it only implements local copies.
    fn copy_to(&self, _layout: &Layout, _target: &Self::Device) -> Result<Self> {
        Err(Error::UnsupportedBackendOperation { op: "copy" })
    }
}

/// Allocation, execution capabilities and completion on a concrete device.
pub trait BackendDevice: Clone + Send + Sync + 'static {
    type Storage: BackendStorage<Device = Self>;

    /// Return false unless the backend implements the operation for this dtype.
    fn supports(&self, _op: BackendOp, _dtype: DType) -> bool {
        false
    }

    /// Wait for work on this device, propagating deferred errors.
    fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedBackendOperation { op: "synchronize" })
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    fn ones(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    fn storage_from_vec<T: WithDType>(&self, data: Vec<T>) -> Result<Self::Storage>;

    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<Self::Storage>;
}
