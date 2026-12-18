//! Device capabilities describe dtype support, independent of input shapes.
//! Storage owns the allocation. A transfer reads only logical elements in
//! row-major order and produces independent storage on the destination.

#[cfg(feature = "cuda")]
pub mod cuda;
mod definition;
pub(crate) mod dispatch;
pub mod native;
#[cfg(feature = "xla")]
pub mod xla;

pub use definition::{KernelDef, KernelSignature};

use crate::{DType, Error, LayoutRef, OpId, Result, Shape, TensorElement};

/// Only devices with a compiled eager implementation can reach kernel dispatch.
pub(crate) enum EagerDevice {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(usize),
}

/// Backend-owned allocations and layout-aware storage operations.
pub trait BackendStorage: Send + Sync + Sized + 'static {
    type Device: BackendDevice<Storage = Self>;

    fn dtype(&self) -> DType;

    fn device(&self) -> &Self::Device;

    fn try_clone(&self, layout: LayoutRef<'_>) -> Result<Self>;

    fn to_dtype(&self, layout: LayoutRef<'_>, dtype: DType) -> Result<Self>;

    /// Copy a logical view between devices of this backend. A backend must
    /// explicitly opt in, even if it only implements local copies.
    fn copy_to(&self, _layout: LayoutRef<'_>, _target: &Self::Device) -> Result<Self> {
        Err(Error::UnsupportedBackendOperation { op: "copy" })
    }
}

/// Allocation, execution capabilities and completion on a concrete device.
pub trait BackendDevice: Clone + Send + Sync + 'static {
    type Storage: BackendStorage<Device = Self>;

    /// A direct implementation, if registered on this device.
    fn kernel(&self, _op: OpId) -> Option<&'static KernelDef> {
        None
    }

    /// Backends can also advertise views and composite operations.
    fn supported_dtypes(&self, op: OpId) -> &'static [DType] {
        self.kernel(op).map_or(&[], |kernel| kernel.dtypes)
    }

    fn supports(&self, op: OpId, dtype: DType) -> bool {
        self.supported_dtypes(op).contains(&dtype)
    }

    /// Wait for work on this device, propagating deferred errors.
    fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedBackendOperation { op: "synchronize" })
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    fn ones(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    fn storage_from_vec<T: TensorElement>(&self, data: Vec<T>) -> Result<Self::Storage>;

    fn storage_from_slice<T: TensorElement>(&self, data: &[T]) -> Result<Self::Storage>;
}
