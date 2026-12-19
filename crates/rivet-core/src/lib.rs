#![deny(clippy::unwrap_used)]

pub mod backend;
#[cfg(feature = "bench-internals")]
pub mod bench;
pub mod error;
pub mod ir;
pub use ir::{FrozenProgram, IrKind, LoweringContext, LoweringTarget, Program, make_ir, trace_jit};
pub mod tensor;

#[cfg(feature = "cuda")]
pub use backend::cuda::{CudaDevice, CudaStorage, cuda_device_count};
pub use backend::native::{
    CPU_KERNELS, CPU_STORAGE_ALIGNMENT, CpuDevice, CpuStorage, CpuStorageMutRef, CpuStorageRef,
    TensorAllocator, allocator, openblas_info,
};
pub use backend::{KernelDef, KernelSignature};
pub use error::{Error, Result};
pub use tensor::ad::{
    DerivativeTree, DiffValue, JetSpec, JetTerms, LinearMap, Pullback, grad, hessian, jacfwd,
    jacrev, jet, jet_indexed, jet_sparse, jet_with_options, jvp, linearize, value_and_grad, vjp,
};
pub use tensor::ops::{
    BinaryOp, CmpOp, InferOptions, JetKind, JvpKind, OpArity, OpFamily, OpId, OpInfo, OpKind,
    OpOutput, OpParams, OpScalar, OpSchema, OutputSpec, PRIMITIVES, Primitive, PrimitiveId,
    PrimitiveOp, ReduceOp, UnaryOp, bind, primitives,
};
pub use tensor::{
    AdvancedIndex, BackendKind, ConvOptions, CpuTensorView, DType, Device, DeviceLocation,
    ExactOutput, ExclusiveTensor, FftNorm, Generator, GridIndexing, GridPadding, GridSampleOptions,
    InferredTensor, Layout, LayoutRef, LinspaceElement, MatrixSide, PadMode, PaddingSide,
    Pool2dOptions, RangeElement, ResizeMode, ResizeOptions, Shape, SpatialLayout, StftOptions,
    Storage, StorageLayout, StridedIndex, StridedLayout, Tensor, TensorDimIter, TensorElement,
    TensorId, TensorIndex, TensorSpec, TraceId, TransformContext, TransformFrame, TransformKind,
    TriangularOptions, WithDType, givens_rotation, random,
};
