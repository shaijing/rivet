use super::Tensor;
use crate::{DType, Device, Result};
use std::sync::Arc;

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
        check_untracked!("to_device", self);
        if self.device().same_device(device) {
            return Ok(self.untracked_alias());
        }

        self.copy_to(device)
    }

    /// Copy the logical elements to independent contiguous storage, including
    /// when the target is the current device.
    pub fn copy_to(&self, device: &Device) -> Result<Self> {
        check_untracked!("copy_to", self);
        let storage = self.storage().to_device(self.layout(), device)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }

    /// Copy a batch synchronously in input order. Each output owns its storage.
    pub fn copy_many_to(tensors: &[Self], device: &Device) -> Result<Vec<Self>> {
        check_untracked!("copy_many_to", tensors);
        tensors
            .iter()
            .map(|tensor| tensor.copy_to(device))
            .collect()
    }

    /// Copies the complete backing allocation and preserves this view's layout.
    pub fn copy(&self) -> Result<Self> {
        check_untracked!("copy", self);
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
        check_untracked!("contiguous", self);
        if self.is_contiguous() {
            return Ok(self.untracked_alias());
        }
        self.copy_to(self.device())
    }

    /// Materializes the logical tensor into a new contiguous allocation even
    /// when the input is already contiguous.
    pub fn force_contiguous(&self) -> Result<Self> {
        check_untracked!("force_contiguous", self);
        self.copy_to(self.device())
    }

    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        check_untracked!("to_dtype", self);
        if dtype == self.dtype() {
            return Ok(self.untracked_alias());
        }
        let storage = self.storage().to_dtype(self.layout(), dtype)?;
        Self::from_exact_owned_storage(storage, self.shape().clone())
    }
}
