use crate::tensor::*;

fn parameters(
    device: &Device,
    scale: &Bound<'_, PyAny>,
    zero: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Tensor, Tensor)> {
    let scale = if let Ok(t) = scale.cast::<PyTensor>() {
        t.get().inner.clone()
    } else {
        Tensor::full(scale.extract::<f64>()?, (), device).map_err(input_error)?
    };
    let zero = match zero {
        Some(v) if v.is_instance_of::<PyTensor>() => v.cast::<PyTensor>()?.get().inner.clone(),
        _ => Tensor::full(
            zero.map(|v| v.extract::<i64>()).transpose()?.unwrap_or(0),
            (),
            device,
        )
        .map_err(input_error)?,
    };
    Ok((scale, zero))
}

#[pymethods]
impl PyTensor {
    fn to_mask(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.to_mask())
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(scale,zero_point=None,*,axis=None))]
    fn quantize(
        &self,
        py: Python<'_>,
        scale: &Bound<'_, PyAny>,
        zero_point: Option<&Bound<'_, PyAny>>,
        axis: Option<isize>,
    ) -> PyResult<Self> {
        let (scale, zero) = parameters(self.inner.device(), scale, zero_point)?;
        py.detach(|| self.inner.quantize(&scale, &zero, axis))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(axis=None))]
    fn quantize_dynamic(
        &self,
        py: Python<'_>,
        axis: Option<isize>,
    ) -> PyResult<(Self, Self, Self)> {
        let (codes, scales, zeros) = py
            .detach(|| self.inner.quantize_dynamic(axis))
            .map_err(input_error)?;
        Ok((codes.into(), scales.into(), zeros.into()))
    }

    #[pyo3(signature=(scale,zero_point=None,*,axis=None,dtype="float32"))]
    fn dequantize(
        &self,
        py: Python<'_>,
        scale: &Bound<'_, PyAny>,
        zero_point: Option<&Bound<'_, PyAny>>,
        axis: Option<isize>,
        dtype: &str,
    ) -> PyResult<Self> {
        let (scale, zero) = parameters(self.inner.device(), scale, zero_point)?;
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.inner.dequantize(&scale, &zero, axis, dtype))
            .map(Self::from)
            .map_err(input_error)
    }
}
