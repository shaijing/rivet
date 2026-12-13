#![deny(clippy::unwrap_used)]

pub mod allocator;
pub mod autograd;
pub mod backend;
mod complex;
pub use complex::{ComplexDType, ComplexTensor};
#[cfg(feature = "bench-internals")]
pub mod bench;
pub mod cpu_backend;
#[cfg(feature = "nvidia-cuda")]
pub mod cuda_backend;
#[cfg(feature = "nvidia-cuda")]
pub use cuda_backend::{
    CudaComplexTensor, CudaDevice, CudaEvent, CudaStats, CudaStorage, CudaTensor,
};
pub mod device;
pub mod dtype;
pub mod error;
pub mod ir;
pub mod layout;
pub mod ops;
pub mod random;
pub mod shape;
mod special;
pub use special::Special;
pub mod storage;
pub mod strided_index;
pub mod tensor;

pub use allocator::TensorAllocator;
pub use backend::BackendOp;
pub use cpu_backend::CPU_STORAGE_ALIGNMENT;
pub use cpu_backend::{CpuDevice, CpuStorage, CpuStorageMutRef, CpuStorageRef};
pub use device::{Device, DeviceLocation};
pub use dtype::{DType, ExactOutput, WithDType};
pub use error::{Error, Result};
pub use layout::Layout;
pub use ops::{
    Arity, BinaryOp, Category, CmpOp, Effects, Implementation, KernelFamily, OpKind, OpSchema,
    ReduceOp, UnaryOp,
};
pub use random::{Generator, RandomKey};
pub use shape::Shape;
pub use storage::Storage;
pub use strided_index::StridedIndex;
pub use tensor::{
    AdvancedIndex, ConvOptions, CpuTensorView, ExclusiveTensor, FftNorm, GridIndexing, GridPadding,
    GridSampleOptions, LinspaceElement, MatrixSide, PadMode, PaddingSide, Pool2dOptions,
    RangeElement, ResizeMode, ResizeOptions, SpatialLayout, StftOptions, Tensor, TensorDimIter,
    TensorId, TensorIndex, TriangularOptions, givens_rotation,
};
