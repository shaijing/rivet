use rivet_core::{DType, Device, Shape, Tensor};

/// Fresh PJRT uploads have no outstanding executable readers.
pub fn writable_seed(values: &[f64], shape: impl Into<Shape>, dtype: DType) -> Tensor {
    let shape = shape.into();
    match dtype {
        DType::F64 => Tensor::from_slice(values, shape, &Device::Cpu),
        DType::F32 => Tensor::from_vec(
            values.iter().map(|&v| v as f32).collect(),
            shape,
            &Device::Cpu,
        ),
        _ => Tensor::from_slice(values, shape, &Device::Cpu).and_then(|t| t.to_dtype(dtype)),
    }
    .unwrap()
}
