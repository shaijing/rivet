//! Storage-independent tensor metadata.
use super::{DType, Device, Shape, Tensor};

/// Logical shape, element type and device, independent of strides and storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec<S = Shape> {
    pub shape: S,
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

/// Inferred dimensions use `None` for unknown extents and `Some(0)` for empty axes.
pub type InferredTensor = TensorSpec<Vec<Option<usize>>>;

impl InferredTensor {
    /// Returns a concrete specification if every extent is known.
    pub fn concrete(&self) -> Option<TensorSpec> {
        Some(TensorSpec::new(
            self.shape.iter().copied().collect::<Option<Vec<_>>>()?,
            self.dtype,
            self.device.clone(),
        ))
    }
}

impl Tensor {
    /// Returns an owned description of this tensor without copying its data.
    pub fn spec(&self) -> TensorSpec {
        TensorSpec::new(self.shape(), self.dtype(), self.device().clone())
    }
}
