#![deny(clippy::unwrap_used)]

pub mod allocator;
pub mod backend;
#[cfg(feature = "bench-internals")]
pub mod bench;
pub mod error;
pub mod random;
pub mod tensor;

pub use allocator::TensorAllocator;
#[cfg(feature = "cuda")]
pub use backend::cuda::{CudaDevice, CudaStorage, cuda_device_count};
pub use backend::native::{
    CPU_KERNELS, CPU_STORAGE_ALIGNMENT, CpuDevice, CpuStorage, CpuStorageMutRef, CpuStorageRef,
};
pub use backend::{KernelDef, KernelSignature};
pub use error::{Error, Result};
pub use random::Generator;
pub use tensor::ops::{
    BinaryOp, CmpOp, ExclusiveOperand, InferOptions, InferredTensor, OP_DEFS, OpArity, OpDef,
    OpFamily, OpId, OpInfo, OpKind, OpOutput, OpParams, OpResult, OpScalar, OpSchema, OutputSpec,
    ReduceOp, TensorSpec, UnaryOp,
};
pub use tensor::{
    AdvancedIndex, ConvOptions, CpuTensorView, DType, Device, DeviceLocation, ExactOutput,
    ExclusiveTensor, FftNorm, GridIndexing, GridPadding, GridSampleOptions, Layout,
    LinspaceElement, MatrixSide, PadMode, PaddingSide, Pool2dOptions, RangeElement, ResizeMode,
    ResizeOptions, Shape, SpatialLayout, StftOptions, Storage, StridedIndex, Tensor, TensorDimIter,
    TensorElement, TensorId, TensorIndex, TriangularOptions, WithDType, givens_rotation,
};
