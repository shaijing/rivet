use rivet_core::{DType, Device, Shape, Tensor};

/// Pointer reuse requires a transferable CPU allocation. A cast on CPU
/// produces PJRT-owned memory, which must be copied before a Host write.
pub fn writable_seed(values: &[f64], shape: impl Into<Shape>, dtype: DType) -> Tensor {
    Tensor::from_slice(values, shape, &Device::Host)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .cpu()
        .unwrap()
}
