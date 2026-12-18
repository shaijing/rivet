//! Storage-independent tensor metadata.
use super::{DType, Device, Shape, Tensor};

/// Logical shape, element type and device, independent of strides and storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub shape: Shape,
    pub dtype: DType,
    pub device: Device,
}

impl TensorSpec {
    pub fn new(shape: impl Into<Shape>, dtype: DType, device: Device) -> Self {
        Self {
            shape: shape.into(),
            dtype,
            device,
        }
    }

    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }
}

impl Tensor {
    /// Returns an owned description of this tensor without copying its data.
    pub fn spec(&self) -> TensorSpec {
        TensorSpec::new(self.shape(), self.dtype(), self.device().clone())
    }
}
