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

pub mod ad;
mod axis;
pub(crate) mod batch;
pub mod control;
use crate::backend::xla::PjrtBufferExt;
pub(crate) use crate::tensor::axis::resolve as resolve_axis;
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

mod tracer;
pub(crate) mod transform;
pub(crate) mod vmap;

pub use rivet_kernels::buffer::StridedIndex;

pub use crate::tensor::device::Device;
pub use crate::tensor::dtype::{DType, TensorElement, WithDType};
pub use crate::tensor::layout::{Layout, LayoutRef, StorageLayout, StridedLayout};
pub use crate::tensor::ops::access::CpuTensorView;
pub use crate::tensor::ops::construction::RangeElement;
pub use crate::tensor::ops::slice::TensorIndex;
pub use crate::tensor::ops::{
    AdvancedIndex, ConvOptions, FftNorm, GridIndexing, GridPadding, GridSampleOptions,
    LinspaceElement, MatrixSide, PadMode, PaddingSide, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout, StftOptions, TensorDimIter, TriangularOptions, givens_rotation,
};
pub use crate::tensor::output::ExactOutput;
pub use crate::tensor::random::Generator;
pub use crate::tensor::shape::Shape;
pub use crate::tensor::spec::{InferredTensor, TensorSpec};
pub use crate::tensor::transform::{TraceId, TransformContext, TransformFrame, TransformKind};

pub(crate) use crate::for_each_dtype;

pub(crate) use crate::tensor::shape::checked_element_count;

/// Unique identifier for a logical tensor node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(u64);

impl TensorId {
    fn new() -> Self {
        static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);
        Self(NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// The allocation and element addressing for one concrete view.
/// Views share an allocation but keep independent strides and offsets.
#[derive(Debug)]
struct ConcreteTensor {
    storage: rivet_pjrt::PjrtBuffer,
    layout: StridedLayout,
}

// Count concrete tensor nodes, including exclusive ones. Tensor handle
// clones share a node. Raw buffer exports and weak upgrades are snapshots.
impl Drop for ConcreteTensor {
    fn drop(&mut self) {
        self.storage
            .client_counter()
            .fetch_sub(1, Ordering::Release);
    }
}

impl ConcreteTensor {
    fn new(storage: rivet_pjrt::PjrtBuffer, layout: StridedLayout) -> Self {
        storage.client_counter().fetch_add(1, Ordering::Relaxed);
        Self { storage, layout }
    }

    fn is_only_view(&self) -> bool {
        self.storage.client_counter().load(Ordering::Acquire) == 1
    }

    fn bytes_mut(&mut self) -> crate::Result<&mut [u8]> {
        if let Some(fresh) = self.storage.cpu_write_copy().map_err(crate::Error::Pjrt)? {
            let layout = std::mem::take(&mut self.layout);
            *self = Self::new(fresh, layout);
        }
        self.storage.cpu_bytes_mut().map_err(crate::Error::Pjrt)
    }

    fn layout<'a>(&'a self, spec: &'a TensorSpec) -> LayoutRef<'a> {
        LayoutRef::from_parts(&spec.shape, &self.layout)
    }
}

/// Representation of a tensor value. Logical metadata lives on the node
/// so shape and dtype queries do not need to inspect the representation.
#[derive(Debug)]
enum TensorRepr {
    Concrete(ConcreteTensor),
    Tracer(tracer::Tracer),
}

impl TensorRepr {
    // Wrapped views preserve their layout. An IR input ends the chain without storage.
    // Data access and primitive binding check the logical representation first.
    fn backing(&self) -> std::result::Result<&ConcreteTensor, TraceId> {
        let mut repr = self;
        loop {
            match repr {
                Self::Concrete(value) => return Ok(value),
                // A batch tracer hides an axis. Its logical shape cannot
                // be paired with the physical tensor's strides.
                Self::Tracer(t) if matches!(t.value, tracer::TraceValue::Batch(_)) => {
                    return Err(t.frame.id);
                }
                Self::Tracer(t) => repr = &t.primal().ok_or(t.frame.id)?.0.repr,
            }
        }
    }

    fn try_into_exclusive(self) -> std::result::Result<ConcreteTensor, Self> {
        match self {
            Self::Concrete(mut value) if value.is_only_view() => {
                value.storage.detach_weak();
                Ok(value)
            }
            other => Err(other),
        }
    }
}

#[derive(Debug)]
struct Tensor_ {
    id: TensorId,
    spec: TensorSpec,
    repr: TensorRepr,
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
    spec: TensorSpec,
    value: ConcreteTensor,
}

impl ExclusiveTensor {
    /// Copy CPU elements into a private contiguous allocation. Call
    /// Tensor::try_into_exclusive to transfer a unique view directly.
    pub fn copy_from_tensor(source: &Tensor) -> crate::Result<Self> {
        source.require_concrete()?;
        if !source.storage()?.can_transfer_exclusively() {
            return Err(crate::Error::InvalidArgument {
                op: "copy_from_tensor",
                reason: "exclusive access requires host-accessible CPU storage (call cpu() first)",
            });
        }
        source
            .copy_to(source.device())?
            .try_into_exclusive()
            .map_err(|_| crate::Error::InvalidArgument {
                op: "copy_from_tensor",
                reason: "cannot obtain exclusive storage",
            })
    }

    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }

    pub fn shape(&self) -> &Shape {
        &self.spec.shape
    }

    pub fn dims(&self) -> &[usize] {
        self.spec.dims()
    }

    pub fn dtype(&self) -> DType {
        self.spec.dtype
    }

    pub fn device(&self) -> &Device {
        &self.spec.device
    }

    pub fn layout(&self) -> LayoutRef<'_> {
        LayoutRef::from_parts(&self.spec.shape, &self.value.layout)
    }

    pub fn storage_layout(&self) -> StorageLayout<'_> {
        StorageLayout::Strided(self.layout())
    }

    pub fn stride(&self) -> &[usize] {
        self.value.layout.stride()
    }

    /// Transfers the allocation, physical layout and logical specification.
    pub fn into_parts(mut self) -> (rivet_pjrt::PjrtBuffer, StridedLayout, TensorSpec) {
        let layout = std::mem::take(&mut self.value.layout);
        (self.value.storage.clone(), layout, self.spec)
    }

    /// Borrow the full dense PJRT CPU allocation, including any view offset.
    pub fn cpu_bytes_mut(&mut self) -> crate::Result<&mut [u8]> {
        self.value.bytes_mut()
    }

    /// Restore an immutable tensor with the same PJRT storage and layout.
    pub fn into_tensor(self) -> crate::Result<Tensor> {
        Ok(Tensor::from_concrete(self.spec, self.value))
    }
}
