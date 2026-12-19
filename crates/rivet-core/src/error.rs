use crate::DType;

/// Errors returned by the tensor foundation.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Pjrt(rivet_pjrt::Error),
    #[error("IR: {0}")]
    Ir(String),
    #[error("{0}")]
    KernelArgument(String),
    #[error("creating a tracer requires an active transform scope")]
    NoTransformScope,
    #[error("abstract tracer {0:?} has no primal or physical layout")]
    AbstractTracer(crate::TraceId),
    #[error("tracer {0:?} belongs to an inactive transform scope")]
    InactiveTracer(crate::TraceId),
    #[error("unresolved tracer {0:?} cannot enter eager execution or expose data")]
    UnresolvedTracer(crate::TraceId),

    #[cfg(feature = "tensor-io")]
    #[error("invalid tensor file: {0}")]
    TensorFormat(String),

    #[cfg(feature = "tensor-io")]
    #[error("tensor file I/O: {0}")]
    TensorIo(#[source] std::io::Error),

    #[error("{op}: {reason}")]
    InvalidArgument {
        op: &'static str,
        reason: &'static str,
    },

    #[error("unable to initialize random generator from the operating system")]
    RandomSeedUnavailable,

    #[error("invalid dimension {axis} for rank {rank}")]
    InvalidAxis { axis: isize, rank: usize },

    #[error("duplicate axis {dim}")]
    DuplicateAxis { dim: usize },

    #[error("decimal scale {decimals} cannot be represented for {dtype:?}")]
    InvalidDecimals { decimals: i32, dtype: DType },

    #[error("rounded value does not fit in {dtype:?}")]
    RoundingOverflow { dtype: DType },

    #[error("unknown backend operation {0:?}")]
    UnknownOpId(String),

    #[error("backend does not support {op}")]
    UnsupportedBackendOperation { op: &'static str },

    #[error("got {pairs} padding pairs for a tensor of rank {rank}")]
    InvalidPaddingRank { pairs: usize, rank: usize },

    #[error("invalid {mode} padding ({left}, {right}) on dimension {dim} of size {size}")]
    InvalidPadding {
        mode: &'static str,
        dim: usize,
        size: usize,
        left: usize,
        right: usize,
    },

    #[error("invalid indexing: {reason}")]
    InvalidIndexing { reason: &'static str },

    #[error("invalid slice: {reason}")]
    InvalidSlice { reason: &'static str },

    #[error("slice step cannot be zero")]
    ZeroSliceStep,

    #[error("invalid inferred shape: {reason}")]
    InvalidInferredShape { reason: &'static str },

    #[error("shape is incompatible with the tensor's strides without copying")]
    IncompatibleView,

    #[error("shape mismatch: expected {expected} elements, got {actual}")]
    ShapeMismatch { expected: usize, actual: usize },

    #[error("shape element count overflowed usize")]
    ShapeElementCountOverflow,

    #[error("shape mismatch: lhs={lhs:?}, rhs={rhs:?}")]
    ShapeMismatchBinary { lhs: Vec<usize>, rhs: Vec<usize> },

    #[error("dtype mismatch: lhs={lhs:?}, rhs={rhs:?}")]
    DTypeMismatch { lhs: DType, rhs: DType },

    #[error("invalid dimension {dim} for rank {rank}")]
    InvalidDim { dim: usize, rank: usize },

    #[error("invalid narrow: dim={dim}, start={start}, len={len}, dim_size={dim_size}")]
    InvalidNarrow {
        dim: usize,
        start: usize,
        len: usize,
        dim_size: usize,
    },

    #[error("invalid permutation {0:?}")]
    InvalidPermutation(Vec<usize>),

    #[error("cannot reshape {from:?} into {to:?}")]
    InvalidReshape { from: Vec<usize>, to: Vec<usize> },

    #[error("unexpected dtype: expected {expected:?}, got {actual:?}")]
    UnexpectedDType { expected: DType, actual: DType },

    #[error("integer value {value} does not fit in {dtype:?}")]
    IntegerOutOfRange { value: i64, dtype: DType },

    #[error("unsupported dtype {dtype:?} for {op}")]
    UnsupportedDType { dtype: DType, op: &'static str },

    #[error("unsupported dtype {dtype:?} for {op}")]
    UnsupportedDTypeForOp { op: &'static str, dtype: DType },

    #[error("invalid operand {value} for {op}: {reason}")]
    InvalidIntegerOperand {
        op: &'static str,
        value: i64,
        reason: &'static str,
    },

    #[error("division by zero for dtype {dtype:?}")]
    DivisionByZero { dtype: DType },

    #[error("device mismatch")]
    DeviceMismatch,

    #[error("storage access out of bounds")]
    StorageOutOfBounds,

    #[error("aligned allocation failed: {bytes} bytes with {alignment}-byte alignment")]
    AllocationFailed { bytes: usize, alignment: usize },

    #[error("aligned buffers do not support zero-sized element types")]
    UnsupportedZeroSizedType,

    #[error("aligned buffer is not fully initialized: initialized {initialized} of {len}")]
    UninitializedStorage { initialized: usize, len: usize },

    #[error("invalid layout: shape rank is {rank}, stride rank is {stride_len}")]
    InvalidLayout { rank: usize, stride_len: usize },

    #[error("cannot broadcast shapes {lhs:?} and {rhs:?}")]
    InvalidBroadcast { lhs: Vec<usize>, rhs: Vec<usize> },

    #[error("invalid rank: expected {expected}, got {actual}")]
    InvalidRank { expected: usize, actual: usize },

    #[error("invalid concat dimension {dim} for rank {rank}")]
    InvalidConcatDim { dim: usize, rank: usize },

    #[error("chunk count must be greater than zero, got {chunks}")]
    InvalidChunkCount { chunks: usize },

    #[error("tensor list cannot be empty")]
    EmptyTensorList,

    #[error("range step must not be zero")]
    InvalidRangeStep,

    #[error("range progression overflowed or stopped making progress")]
    RangeOverflow,

    #[error("cannot apply {op} to an empty reduction along dimension {dim}")]
    EmptyReduction { op: &'static str, dim: usize },

    #[error(
        "reduction {op} along dimension {dim} requires at least {minimum} elements, got {actual}"
    )]
    InvalidReduction {
        op: &'static str,
        dim: usize,
        minimum: usize,
        actual: usize,
    },

    #[error("matmul shape mismatch: lhs={lhs:?}, rhs={rhs:?}")]
    MatmulShapeMismatch { lhs: Vec<usize>, rhs: Vec<usize> },

    #[error("unsupported matmul dtype {dtype:?}")]
    UnsupportedMatmulDType { dtype: DType },

    #[error("unsupported matmul layout")]
    UnsupportedMatmulLayout,

    #[error("unsupported layout for {op}: expected contiguous storage")]
    UnsupportedLayoutForOp { op: &'static str },

    #[error("{routine} failed with LAPACK info={info}")]
    Lapack { routine: &'static str, info: i32 },

    #[error("matrix is not positive definite at leading minor {minor}")]
    NotPositiveDefinite { minor: usize },

    #[error("matrix has a zero pivot at index {index}")]
    SingularPivot { index: usize },

    #[error("triangular matrix has a zero diagonal at index {index}")]
    SingularMatrix { index: usize },

    #[error("triangular matrix in flattened batch {batch} has a zero diagonal at index {index}")]
    BatchedSingularMatrix { batch: usize, index: usize },

    #[error("{op} received negative index {value}")]
    NegativeIndex { op: &'static str, value: i64 },

    #[error("{op} index {index} is out of bounds for dimension size {size}")]
    InvalidIndex {
        op: &'static str,
        index: usize,
        size: usize,
    },

    #[error("{op} requires a non-empty tensor")]
    EmptyTensorForOp { op: &'static str },

    #[error("{op} cannot use tensors that share storage")]
    StorageAliasConflict { op: &'static str },

    #[error("invalid unfold: dim={dim}, size={size}, step={step}, dim_size={dim_size}")]
    InvalidUnfold {
        dim: usize,
        size: usize,
        step: usize,
        dim_size: usize,
    },
    #[error("top-k count {k} exceeds axis length {size}")]
    InvalidTopK { k: usize, size: usize },

    #[error("{op} requires a finite value in [0, {upper}], got {value}")]
    InvalidQuantile {
        op: &'static str,
        upper: u8,
        value: f64,
    },

    #[error("rtol and atol must be finite and nonnegative")]
    InvalidTolerance,

    #[error("num_classes must be positive, got {num_classes}")]
    InvalidClassCount { num_classes: usize },

    #[error("one_hot label {label} is outside [0, {num_classes})")]
    InvalidClassIndex { label: i64, num_classes: usize },
}

pub type Result<T> = std::result::Result<T, Error>;

impl From<rivet_host::Error> for Error {
    fn from(error: rivet_host::Error) -> Self {
        use rivet_host::Error as Host;
        match error {
            Host::AllocationFailed { bytes, alignment } => {
                Self::AllocationFailed { bytes, alignment }
            }
            Host::UnsupportedZeroSizedType => Self::UnsupportedZeroSizedType,
            Host::UninitializedStorage { initialized, len } => {
                Self::UninitializedStorage { initialized, len }
            }
            Host::ShapeElementCountOverflow => Self::ShapeElementCountOverflow,
            Host::BufferLength { expected, actual } => Self::ShapeMismatch { expected, actual },
            Host::BufferShape { expected, actual } => Self::ShapeMismatchBinary {
                lhs: expected,
                rhs: actual,
            },
            Host::BufferDType { expected, actual } => Self::UnexpectedDType { expected, actual },
            Host::StorageOutOfBounds => Self::StorageOutOfBounds,
        }
    }
}
impl From<rivet_kernels::lapack::Error> for Error {
    fn from(err: rivet_kernels::lapack::Error) -> Self {
        use rivet_kernels::lapack::Error::*;
        match err {
            Host(err) => err.into(),
            Lapack { routine, info } => Self::Lapack { routine, info },
            SingularPivot { index } => Self::SingularPivot { index },
            NotPositiveDefinite { minor } => Self::NotPositiveDefinite { minor },
            ShapeElementCountOverflow => Self::ShapeElementCountOverflow,
        }
    }
}

impl From<rivet_kernels::linalg::Error> for Error {
    fn from(err: rivet_kernels::linalg::Error) -> Self {
        use rivet_kernels::linalg::Error::*;
        match err {
            Host(e) => e.into(),
            InvalidRankOperands => Self::InvalidArgument {
                op: "rank_update",
                reason: "operand count does not match the rank update kind",
            },
            InvalidRank { expected, actual } => Self::InvalidRank { expected, actual },
            MatmulShapeMismatch { lhs, rhs } => Self::MatmulShapeMismatch { lhs, rhs },
            ShapeMismatchBinary { lhs, rhs } => Self::ShapeMismatchBinary { lhs, rhs },
            StorageOutOfBounds => Self::StorageOutOfBounds,
            ShapeElementCountOverflow => Self::ShapeElementCountOverflow,
            BatchedSingularMatrix { batch, index } => Self::BatchedSingularMatrix { batch, index },
        }
    }
}

impl From<rivet_kernels::factory::Error> for Error {
    fn from(err: rivet_kernels::factory::Error) -> Self {
        use rivet_kernels::factory::Error::*;
        match err {
            InvalidRangeStep => Self::InvalidRangeStep,
            RangeOverflow => Self::RangeOverflow,
            Host(e) => e.into(),
        }
    }
}
