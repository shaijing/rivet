//! Device capabilities describe dtype support, independent of input shapes.
//! Storage owns the allocation. A transfer reads only logical elements in
//! row-major order and produces independent storage on the destination.

use crate::{DType, Error, Layout, Result, Shape, WithDType};

/// Operations with a device-level capability query. For index and mask
/// operations the dtype is that of the data tensor, not the index or mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BackendOp {
    Copy,
    Cast,
    IndexSelect,
    Sum,
    Matmul,
    LogSumExp,
    MaskFill,
    Pad,
}

impl std::str::FromStr for BackendOp {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self> {
        match name {
            "copy" => Ok(Self::Copy),
            "cast" => Ok(Self::Cast),
            "index_select" => Ok(Self::IndexSelect),
            "sum" => Ok(Self::Sum),
            "matmul" => Ok(Self::Matmul),
            "log_sum_exp" => Ok(Self::LogSumExp),
            "mask_fill" => Ok(Self::MaskFill),
            "pad" => Ok(Self::Pad),
            _ => Err(Error::UnknownBackendOp(name.to_owned())),
        }
    }
}

/// Backend-owned allocations and layout-aware storage operations.
pub trait BackendStorage: Send + Sync + Sized + 'static {
    type Device: BackendDevice<Storage = Self>;

    fn dtype(&self) -> DType;

    fn device(&self) -> &Self::Device;

    fn try_clone(&self, layout: &Layout) -> Result<Self>;

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self>;

    /// Copy a logical view between devices of this backend. A backend must
    /// explicitly opt in, even if it only implements local copies.
    fn copy_to(&self, _layout: &Layout, _target: &Self::Device) -> Result<Self> {
        Err(Error::UnsupportedBackendOperation { op: "copy" })
    }
}

/// Allocation, execution capabilities and completion on a concrete device.
pub trait BackendDevice: Clone + Send + Sync + 'static {
    type Storage: BackendStorage<Device = Self>;

    /// Return false unless the backend implements the operation for this dtype.
    fn supports(&self, _op: BackendOp, _dtype: DType) -> bool {
        false
    }

    /// Wait for work on this device, propagating deferred errors.
    fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedBackendOperation { op: "synchronize" })
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    fn ones(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    fn storage_from_vec<T: WithDType>(&self, data: Vec<T>) -> Result<Self::Storage>;

    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<Self::Storage>;
}
