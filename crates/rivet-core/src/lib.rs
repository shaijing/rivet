#![deny(clippy::unwrap_used)]

pub mod allocator;
pub mod backend;
#[cfg(feature = "bench-internals")]
pub mod bench;
pub mod device;
pub mod dtype;
pub mod error;
pub mod layout;
pub mod ops;
pub mod random;
pub mod shape;
pub mod storage;
pub mod strided_index;
pub mod tensor;

pub use allocator::TensorAllocator;
pub use backend::{CPU_STORAGE_ALIGNMENT, CpuDevice, CpuStorage, CpuStorageMutRef, CpuStorageRef};
pub use device::{Device, DeviceLocation};
pub use dtype::{DType, ExactOutput, WithDType};
pub use error::{Error, Result};
pub use layout::Layout;
pub use ops::{BinaryOp, CmpOp, OpId, ReduceOp, UnaryOp};
pub use random::Generator;
pub use shape::Shape;
pub use storage::Storage;
pub use strided_index::StridedIndex;
pub use tensor::{
    AdvancedIndex, ConvOptions, CpuTensorView, ExclusiveTensor, FftNorm, GridIndexing, GridPadding,
    GridSampleOptions, LinspaceElement, MatrixSide, PadMode, PaddingSide, Pool2dOptions,
    RangeElement, ResizeMode, ResizeOptions, SpatialLayout, StftOptions, Tensor, TensorDimIter,
    TensorId, TensorIndex, TriangularOptions, givens_rotation,
};
