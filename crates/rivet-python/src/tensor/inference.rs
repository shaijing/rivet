use super::*;
use rivet_core::{InferOptions, TensorSpec};

fn operand(value: &Bound<'_, PyAny>) -> PyResult<TensorSpec> {
    if let Ok(tensor) = value.extract::<PyRef<'_, PyTensor>>() {
        return Ok(tensor.inner.spec());
    }
    if let Ok(dict) = value.cast::<PyDict>() {
        let device = dict
            .get_item("device")?
            .map(|v| device_from_name(v.extract()?))
            .transpose()?
            .unwrap_or_default();
        return Ok(TensorSpec::new(
            dict.get_item("shape")?
                .ok_or_else(|| PyValueError::new_err("expected shape"))?
                .extract::<Vec<usize>>()?,
            dtype_from_name(
                dict.get_item("dtype")?
                    .ok_or_else(|| PyValueError::new_err("expected dtype"))?
                    .extract()?,
            )?,
            device,
        ));
    }
    let (shape, dtype): (Vec<usize>, String) = value.extract()?;
    Ok(TensorSpec::new(
        shape,
        dtype_from_name(&dtype)?,
        Device::Cpu,
    ))
}

fn options(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<InferOptions> {
    let mut p = InferOptions::default();
    let Some(kwargs) = kwargs else { return Ok(p) };
    for (key, v) in kwargs.iter() {
        let key = key.extract::<String>()?;
        macro_rules! fields {
            ($($field:ident),+) => {
                match key.as_str(){
                    $(stringify!($field)=>p.$field=v.extract()?,)+
                    "dtype"=>p.dtype=Some(dtype_from_name(v.extract()?)?),
                    "size"=>p.size=if let Ok(n)=v.extract::<usize>(){vec![n]}else{v.extract()?},
                    "indices"=>p.indices=v.try_iter()?.map(|item|parse_index(&item?)).collect::<PyResult<_>>()?,
                    _=>return Err(PyValueError::new_err(format!("unknown inference option: {key}")))
                }
            };
        }
        fields!(
            shape,
            dim,
            dims,
            keepdim,
            correction,
            transpose,
            right_side,
            offset,
            start,
            step,
            k,
            n,
            range,
            padding,
            array_positions,
            source,
            destination,
            equation,
            xy,
            channels_last,
            kernel,
            stride,
            dilation,
            output_padding,
            groups,
            center,
            onesided
        );
    }
    Ok(p)
}

fn metadata<'py>(
    py: Python<'py>,
    shape: impl ExactSizeIterator<Item = Option<usize>>,
    dtype: DType,
    device: &Device,
) -> PyResult<Bound<'py, PyDict>> {
    let obj = PyDict::new(py);
    obj.set_item("shape", PyTuple::new(py, shape)?)?;
    obj.set_item("dtype", dtype.name())?;
    obj.set_item(
        "device",
        match device {
            Device::Cpu => "cpu",
        },
    )?;
    Ok(obj)
}

#[pymethods]
impl PyTensor {
    /// Return shape, dtype and device without reading tensor data.
    fn spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        metadata(
            py,
            self.inner.dims().iter().copied().map(Some),
            self.inner.dtype(),
            self.inner.device(),
        )
    }

    /// Infer output metadata from tensors or (shape, dtype) pairs. Unknown extents are None.
    #[staticmethod]
    #[pyo3(signature=(op, inputs, **kwargs))]
    fn infer<'py>(
        py: Python<'py>,
        op: &str,
        inputs: &Bound<'py, PyAny>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let id = op.parse::<OpId>().map_err(input_error)?;
        let xs = inputs
            .try_iter()?
            .map(|value| operand(&value?))
            .collect::<PyResult<Vec<_>>>()?;
        let out = id.infer(&xs, &options(kwargs)?).map_err(input_error)?;
        let result = PyDict::new(py);
        result.set_item("output", out.output.name())?;
        result.set_item("iterator_len", out.iterator_len)?;
        result.set_item(
            "tensors",
            out.tensors
                .into_iter()
                .map(|t| metadata(py, t.shape.into_iter(), t.dtype, &t.device))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        Ok(result)
    }
}
