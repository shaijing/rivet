use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::ShapeRule;
use crate::{DType, Device, Result};
use std::sync::Arc;

impl Tensor {
    /// Return the same CPU view or download the logical CUDA elements.
    pub fn cpu(&self) -> Result<Self> {
        self.to_device(&Device::Cpu)
    }

    /// Move to a visible CUDA ordinal, retaining an existing same-device view.
    pub fn cuda(&self, ordinal: usize) -> Result<Self> {
        #[cfg(feature = "nvidia-cuda")]
        if self.device().location() == (crate::DeviceLocation::Cuda { ordinal }) {
            return Ok(self.untracked_alias());
        }
        #[cfg(feature = "nvidia-cuda")]
        {
            self.to_device(&Device::shared_cuda(ordinal)?)
        }
        #[cfg(not(feature = "nvidia-cuda"))]
        {
            let _ = ordinal;
            Err(crate::Error::UnsupportedBackendOperation {
                op: "cuda (enable nvidia-cuda)",
            })
        }
    }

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
            return Ok(self.untracked_alias());
        }

        self.copy_to(device)
    }

    /// Copy the logical elements to independent contiguous storage, including
    /// when the target is the current device.
    pub fn copy_to(&self, device: &Device) -> Result<Self> {
        let storage = self.storage_handle().to_device(self.layout(), device)?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record_shape(self, || ShapeRule::Copy(self.device().clone()))?;
        Ok(output)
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
        let output = Self::from_parts_checked(
            Arc::new(storage),
            self.layout().clone(),
            self.dtype(),
            self.device().clone(),
        )?;
        #[cfg(feature = "autograd")]
        let output = output.record_shape(self, || ShapeRule::Copy(self.device().clone()))?;
        Ok(output)
    }

    /// Returns this handle for contiguous tensors, otherwise materializes the
    /// logical row-major order into exactly-sized storage.
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.untracked_alias());
        }
        self.copy_to(self.device())
    }

    /// Materializes the logical tensor into a new contiguous allocation even
    /// when the input is already contiguous.
    pub fn force_contiguous(&self) -> Result<Self> {
        self.copy_to(self.device())
    }

    /// Promote an F16 or BF16 value to an independent, contiguous F32 leaf.
    ///
    /// Gradients accumulate on the returned leaf in F32. Promotion starts a
    /// new graph and cannot recover precision lost when storing the input.
    /// Use [`Self::require_grad`] directly for F32 or F64 inputs.
    #[cfg(feature = "autograd")]
    pub fn require_grad_f32(&self) -> Result<Self> {
        if !matches!(self.dtype(), DType::F16 | DType::BF16) {
            return Err(crate::Error::Autograd(crate::autograd::AutogradError {
                kind: crate::autograd::AutogradErrorKind::InvalidLeaf,
                op: "require_grad_f32",
                dtype: self.dtype(),
                reason: "explicit F32 promotion requires float16 or bfloat16 input".into(),
            }));
        }
        self.to_dtype(DType::F32)?.require_grad()
    }

    /// Convert elements in logical order. F32/F64 casts convert directions
    /// to the destination dtype and cotangents back to the original dtype.
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        if !matches!(self.dtype(), DType::F32 | DType::F64)
            || !matches!(dtype, DType::F32 | DType::F64)
        {
            check_untracked!("to_dtype", self);
        }
        if dtype == self.dtype() {
            return Ok(self.untracked_alias());
        }
        let storage = self.storage().to_dtype(self.layout(), dtype)?;
        let output = Self::from_exact_owned_storage(storage, self.shape().clone())?;
        #[cfg(feature = "autograd")]
        let output = output.record([self], || {
            use crate::autograd::{TapeFragment, VjpRule};
            Ok(VjpRule::Direct(TapeFragment::Cast(self.dtype(), dtype)))
        })?;
        Ok(output)
    }
}
