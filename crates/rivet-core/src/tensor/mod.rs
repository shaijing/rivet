use crate::storage::Storage;
use crate::{DType, Device, Layout};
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

// Elide argument evaluation entirely in feature-off builds.
macro_rules! check_untracked {
    ($op:expr, $($input:expr),+ $(,)?) => {{
        #[cfg(feature = "autograd")]
        {
            use crate::tensor::tracking::inputs::CheckInput as _;
            $(($input).check_input($op)?;)+
        }
    }};
}

mod access;
mod advanced;
#[cfg(feature = "autograd")]
mod autograd;
mod axis;
mod basic;
mod construction;
mod contractions;
mod convert;
mod counts;
mod factories;
mod index;
#[cfg(feature = "tensor-io")]
mod io;
mod linalg;
mod linear;
#[cfg(feature = "autograd")]
pub(crate) use linear::ScaledNorm;
mod masks;
mod numerics;
mod ops;
#[cfg(feature = "nvidia-cuda")]
mod optim;
mod ordering;
mod padding;
mod quantization;
mod reductions;
mod sampling;
mod sequence;
mod slice;
mod spatial;
pub(crate) mod spatial_cuda;
mod spectral;
mod tracking;
mod view;

pub use access::CpuTensorView;
pub use advanced::{AdvancedIndex, TensorDimIter};
pub use construction::RangeElement;
pub use factories::{GridIndexing, LinspaceElement};
pub use linalg::{MatrixSide, TriangularOptions, givens_rotation};
pub use padding::PadMode;
pub use sequence::PaddingSide;
pub use slice::TensorIndex;
pub use spatial::{
    ConvOptions, GridPadding, GridSampleOptions, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout,
};
pub use spectral::{FftNorm, StftOptions};

/// Unique identifier for a logical tensor node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TensorId(u64);

impl TensorId {
    /// Numeric identity used by graph descriptions in this process.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    pub(crate) fn new() -> Self {
        static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);
        Self(NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Debug)]
struct Tensor_ {
    id: TensorId,
    #[cfg(feature = "autograd")]
    history: Option<Arc<crate::autograd::graph::Node>>,
    /// Immutable backing allocation shared by view tensors.
    storage: Arc<Storage>,
    layout: Layout,
    dtype: DType,
    device: Device,
}

/// A cheap, reference-counted tensor handle.
#[derive(Debug, Clone)]
pub struct Tensor(Arc<Tensor_>);

#[cfg(feature = "bench-internals")]
pub(crate) const TENSOR_METADATA_BYTES: usize = size_of::<Tensor_>();

/// A tensor whose handle and backing storage have been moved out of the
/// reference-counted [`Tensor`] representation.
///
/// This type is intentionally not `Clone`: it is the proof object used by
/// mutable zero-copy consumers such as an ownership-transferring DLPack
/// export. Dropping it releases the backing allocation.
#[derive(Debug)]
pub struct ExclusiveTensor {
    pub(crate) storage: crate::storage::Storage,
    pub(crate) layout: Layout,
    pub(crate) dtype: DType,
    pub(crate) device: Device,
}

impl ExclusiveTensor {
    /// Consumes the exclusive tensor and returns its owned storage metadata.
    pub fn into_parts(self) -> (crate::storage::Storage, Layout, DType, Device) {
        let Self {
            storage,
            layout,
            dtype,
            device,
        } = self;
        (storage, layout, dtype, device)
    }
}
