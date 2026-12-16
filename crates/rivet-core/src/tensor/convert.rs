use super::Tensor;
use crate::{DType, Device, Result};
use std::sync::Arc;

crate::tensor::ops::define_ops! { Convert;
    Copy => Tensor::copy, Transfer, Fixed(1) -> Tensor [] => preserve, Structured;
    Cast => Tensor::to_dtype as "cast", Transfer, Fixed(1) -> Tensor [dtype] => special, Structured;
    CopyManyTo => Tensor::copy_many_to, Transfer, Variadic(0) -> List [device] => join, Structured;
    Contiguous => Tensor::contiguous, Transfer, Fixed(1) -> Tensor [] => preserve, Structured;
    ForceContiguous => Tensor::force_contiguous, Transfer, Fixed(1) -> Tensor [] => preserve, Structured;
    ToDevice => Tensor::to_device, Transfer, Fixed(1) -> Tensor [device] => preserve, Structured;
    CopyTo => Tensor::copy_to, Transfer, Fixed(1) -> Tensor [device] => preserve, Structured;
    ToDType => Tensor::to_dtype, Transfer, Fixed(1) -> Tensor [dtype] => special, Structured;
}

impl Tensor {
    /// Waits for all asynchronous work associated with this tensor's device.
    /// CPU tensors are already complete, so this is a no-op on CPU.
    pub fn synchronize(&self) -> Result<()> {
        self.device().synchronize()
    }

    /// Copies the logical tensor to `device` and returns a contiguous result.
    /// Calling this with the same logical device keeps the existing shared
    /// storage, matching the cheap-view behavior of the tensor API.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        if self.device().same_device(device) {
            return Ok(self.clone());
        }

        self.copy_to(device)
    }

    /// Copy the logical elements to independent contiguous storage, including
    /// when the target is the current device.
    pub fn copy_to(&self, device: &Device) -> Result<Self> {
        let storage = self.storage().to_device(self.layout(), device)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    /// Copy a batch synchronously in input order. Each output owns its storage.
    pub fn copy_many_to(tensors: &[Self], device: &Device) -> Result<Vec<Self>> {
        tensors
            .iter()
            .map(|tensor| tensor.copy_to(device))
            .collect()
    }

    /// Copies the complete backing allocation and preserves this view's layout.
    pub fn copy(&self) -> Result<Self> {
        let storage = self.storage().try_clone(self.layout())?;
        Self::from_parts_checked(
            Arc::new(storage),
            self.layout().clone(),
            self.dtype(),
            self.device().clone(),
        )
    }

    /// Returns this handle for contiguous tensors, otherwise materializes the
    /// logical row-major order into exactly-sized storage.
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        self.copy_to(self.device())
    }

    /// Materializes the logical tensor into a new contiguous allocation even
    /// when the input is already contiguous.
    pub fn force_contiguous(&self) -> Result<Self> {
        self.copy_to(self.device())
    }

    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        let storage = self.storage().to_dtype(self.layout(), dtype)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }
}
