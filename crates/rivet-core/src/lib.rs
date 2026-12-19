#![deny(clippy::unwrap_used)]

pub mod backend;
#[cfg(feature = "bench-internals")]
pub mod bench;
pub mod error;
pub mod ir;
pub mod tensor;

pub use rivet_host as host;
pub use rivet_host::{BufferElement, BufferMut, BufferRef, BufferView, BufferViewMut};
pub use rivet_host::{HOST_STORAGE_ALIGNMENT, TensorAllocator, allocator};
pub use rivet_kernels as kernels;
pub use rivet_kernels::lapack::openblas_info;

pub use crate::backend::xla::VendorFfiRegistration;
pub use crate::error::{Error, Result};
pub use crate::ir::control::{
    NestedRegion, RegionCapture, RegionPrimitive, RegionRole, RegionSignature,
};
pub use crate::ir::{
    FrozenProgram, IrKind, LoweringContext, LoweringPlan, LoweringPolicy, LoweringRegistration,
    LoweringRule, LoweringStrategy, LoweringTarget, Program, make_ir, trace_jit,
};
pub use crate::tensor::ad::{
    DerivativeTree, DiffValue, JetSpec, JetTerms, LinearMap, Pullback, grad, hessian, jacfwd,
    jacrev, jet, jet_indexed, jet_sparse, jet_with_options, jvp, linearize, value_and_grad, vjp,
};
pub use crate::tensor::batch::BatchKind;
pub use crate::tensor::control::{
    LoopBound, LoopOptions, LoopValue, ScanOptions, WhileOptions, cond, fori_loop, scan, while_loop,
};
pub use crate::tensor::ops::{
    BinaryOp, CmpOp, InferOptions, JetKind, JvpKind, OpArity, OpFamily, OpId, OpInfo, OpKind,
    OpOutput, OpParams, OpScalar, OpSchema, OutputSpec, PRIMITIVES, ParamKind, ParamRule,
    Primitive, PrimitiveId, PrimitiveOp, ReduceOp, UnaryOp, bind, primitives,
};
pub use crate::tensor::vmap::{VmapAxes, VmapOptions, vmap, vmap_with_options};
pub use crate::tensor::{
    AdvancedIndex, ConvOptions, CpuTensorView, DType, Device, ExactOutput, ExclusiveTensor,
    FftNorm, Generator, GridIndexing, GridPadding, GridSampleOptions, HostBuffer, InferredTensor,
    Layout, LayoutRef, LinspaceElement, MatrixSide, PadMode, PaddingSide, Pool2dOptions,
    RangeElement, ResizeMode, ResizeOptions, Shape, SpatialLayout, StftOptions, Storage,
    StorageLayout, StridedIndex, StridedLayout, Tensor, TensorDimIter, TensorElement, TensorId,
    TensorIndex, TensorSpec, TraceId, TransformContext, TransformFrame, TransformKind,
    TriangularOptions, WeakStorage, WithDType, givens_rotation, random,
};

pub fn cuda_device_count() -> Result<usize> {
    rivet_pjrt::PjrtClient::cuda_device_count().map_err(Error::Pjrt)
}
