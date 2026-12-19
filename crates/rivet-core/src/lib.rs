#![deny(clippy::unwrap_used)]

pub use rivet_host as host;
pub use rivet_host::{BufferElement, BufferMut, BufferRef, BufferView, BufferViewMut};
pub use rivet_kernels as kernels;
pub mod backend;
pub use backend::xla::VendorFfiRegistration;
#[cfg(feature = "bench-internals")]
pub mod bench;
pub mod error;

pub mod ir;
pub use ir::{
    FrozenProgram, IrKind, LoweringContext, LoweringPlan, LoweringPolicy, LoweringRegistration,
    LoweringRule, LoweringStrategy, LoweringTarget, Program, make_ir, trace_jit,
};
pub mod tensor;

pub fn cuda_device_count() -> Result<usize> {
    rivet_pjrt::PjrtClient::cuda_device_count().map_err(Error::Pjrt)
}
pub use error::{Error, Result};
pub use ir::control::{NestedRegion, RegionCapture, RegionPrimitive, RegionRole, RegionSignature};
pub use rivet_host::{HOST_STORAGE_ALIGNMENT, TensorAllocator, allocator};
pub use rivet_kernels::lapack::openblas_info;
pub use tensor::ad::{
    DerivativeTree, DiffValue, JetSpec, JetTerms, LinearMap, Pullback, grad, hessian, jacfwd,
    jacrev, jet, jet_indexed, jet_sparse, jet_with_options, jvp, linearize, value_and_grad, vjp,
};
pub use tensor::batch::BatchKind;
pub use tensor::control::{
    LoopBound, LoopOptions, LoopValue, ScanOptions, WhileOptions, cond, fori_loop, scan, while_loop,
};
pub use tensor::ops::{
    BinaryOp, CmpOp, InferOptions, JetKind, JvpKind, OpArity, OpFamily, OpId, OpInfo, OpKind,
    OpOutput, OpParams, OpScalar, OpSchema, OutputSpec, PRIMITIVES, ParamKind, ParamRule,
    Primitive, PrimitiveId, PrimitiveOp, ReduceOp, UnaryOp, bind, primitives,
};
pub use tensor::vmap::{VmapAxes, VmapOptions, vmap, vmap_with_options};
pub use tensor::{
    AdvancedIndex, ConvOptions, CpuTensorView, DType, Device, ExactOutput, ExclusiveTensor,
    FftNorm, Generator, GridIndexing, GridPadding, GridSampleOptions, HostBuffer, InferredTensor,
    Layout, LayoutRef, LinspaceElement, MatrixSide, PadMode, PaddingSide, Pool2dOptions,
    RangeElement, ResizeMode, ResizeOptions, Shape, SpatialLayout, StftOptions, Storage,
    StorageLayout, StridedIndex, StridedLayout, Tensor, TensorDimIter, TensorElement, TensorId,
    TensorIndex, TensorSpec, TraceId, TransformContext, TransformFrame, TransformKind,
    TriangularOptions, WeakStorage, WithDType, givens_rotation, random,
};
