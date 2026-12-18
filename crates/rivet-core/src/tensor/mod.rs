//! Tensor API, logical devices, views and storage dispatch.
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// Keep numeric dispatch outside the loops that fill typed storage.
macro_rules! numeric_type {
    ($dtype:expr, |$ty:ident| $body:expr) => {{
        macro_rules! run {
            ($t:ty) => {{
                type $ty = $t;
                $body
            }};
        }
        match $dtype {
            crate::DType::U8 => run!(u8),
            crate::DType::U32 => run!(u32),
            crate::DType::I16 => run!(i16),
            crate::DType::I32 => run!(i32),
            crate::DType::I64 => run!(i64),
            crate::DType::F16 => run!(half::f16),
            crate::DType::BF16 => run!(half::bf16),
            crate::DType::F32 => run!(f32),
            crate::DType::F64 => run!(f64),
        }
    }};
}

mod axis;
pub(crate) use axis::resolve as resolve_axis;
mod device;
mod dtype;
#[cfg(feature = "tensor-io")]
mod io;
mod layout;
pub mod ops;
mod output;
pub mod random;
mod shape;
mod spec;
mod storage;
mod strided_index;

pub use device::{Device, DeviceLocation};
pub use dtype::{DType, TensorElement, WithDType};
pub use layout::Layout;
pub use ops::{
    AdvancedIndex, ConvOptions, FftNorm, GridIndexing, GridPadding, GridSampleOptions,
    LinspaceElement, MatrixSide, PadMode, PaddingSide, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout, StftOptions, TensorDimIter, TriangularOptions, givens_rotation,
};
pub use output::ExactOutput;
pub use random::Generator;
pub use shape::Shape;
pub use spec::{InferredTensor, TensorSpec};
pub use storage::Storage;
pub use strided_index::StridedIndex;

pub use ops::access::CpuTensorView;
pub use ops::construction::RangeElement;
pub use ops::slice::TensorIndex;

pub(crate) use dtype::{apply_each_dtype, for_each_dtype};
pub(crate) use layout::ValidatedValues;
pub(crate) use shape::checked_element_count;

/// Unique identifier for a logical tensor node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(u64);

impl TensorId {
    fn new() -> Self {
        static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);
        Self(NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Debug)]
struct Tensor_ {
    id: TensorId,
    /// Immutable backing allocation shared by view tensors.
    storage: Arc<Storage>,
    layout: Layout,
    dtype: DType,
    device: Device,
}

/// A cheap, reference-counted tensor handle.
#[derive(Debug, Clone)]
pub struct Tensor(Arc<Tensor_>);

/// A tensor whose handle and backing storage have been moved out of the
/// reference-counted [`Tensor`] representation.
///
/// This type is intentionally not `Clone`: it is the proof object used by
/// mutable zero-copy consumers such as an ownership-transferring DLPack
/// export. Dropping it releases the backing allocation.
#[derive(Debug)]
pub struct ExclusiveTensor {
    pub(crate) storage: Storage,
    pub(crate) layout: Layout,
    pub(crate) dtype: DType,
    pub(crate) device: Device,
}

impl ExclusiveTensor {
    /// Consumes the exclusive tensor and returns its owned storage metadata.
    pub fn into_parts(self) -> (Storage, Layout, DType, Device) {
        let Self {
            storage,
            layout,
            dtype,
            device,
        } = self;
        (storage, layout, dtype, device)
    }
}
