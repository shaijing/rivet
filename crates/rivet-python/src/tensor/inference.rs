use rivet_core::{InferOptions, TensorSpec};

use crate::tensor::*;

pub(super) fn operand(value: &Bound<'_, PyAny>) -> PyResult<TensorSpec> {
    if let Ok(tensor) = value.extract::<PyRef<'_, PyTensor>>() {
        return Ok(tensor.inner.spec().clone());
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

// Prefer the execution signature, including its defaults. InferOptions also
// allows omitted data values and normalized vectors in place of scalar axes.
fn uses_signature(id: OpId, kwargs: &Bound<'_, PyDict>) -> PyResult<bool> {
    let fields = id.primitive().schema.parameters;
    for (key, value) in kwargs.iter() {
        let name = key.extract::<String>()?;
        if !fields.contains(&name.as_str()) {
            return Ok(false);
        }
        if ((id == OpId::MoveDim && name == "source")
            || (name == "size" && !fields.contains(&"layout") && !fields.contains(&"options")))
            && value.extract::<Vec<isize>>().is_ok()
        {
            return Ok(false);
        }
    }
    match id {
        OpId::Full | OpId::PadConstant | OpId::SliceFill => kwargs.contains("value"),
        OpId::OneHotFill => Ok(kwargs.contains("on_value")? && kwargs.contains("off_value")?),
        OpId::Quantile => kwargs.contains("q"),
        OpId::Percentile => kwargs.contains("p"),
        OpId::RandInt => Ok(kwargs.contains("low")? || kwargs.contains("high")?),
        OpId::Arange | OpId::ArangeStep | OpId::Linspace | OpId::Logspace => kwargs.contains("end"),
        _ => Ok(!kwargs.is_empty()
            || matches!(
                fields,
                ["offset", "dim1", "dim2"] | ["dim", "n", "norm"] | ["bins", "range"]
            )),
    }
}

fn options(
    id: OpId,
    xs: &mut Vec<TensorSpec>,
    kwargs: &Bound<'_, PyDict>,
) -> PyResult<InferOptions> {
    let def = id.primitive();
    let fields = def.schema.parameters;
    if uses_signature(id, kwargs)? {
        if let Some(rng) = kwargs.get_item("rng")?.filter(|v| !v.is_none()) {
            rng.cast::<crate::random::PyGenerator>()?;
        }
        let mut arrays = Vec::new();
        let params = parameters::parameters(id, xs.first().map(|x| x.dtype), kwargs, &mut arrays)?;
        xs.extend(arrays.iter().map(Tensor::spec).cloned());
        return Ok(params.infer_options());
    }
    let mut p = InferOptions::default();
    if matches!(id, OpId::OneHotFill | OpId::OneHotAs | OpId::Dequantize) {
        p.dtype = Some(DType::F32);
    }
    if matches!(
        id,
        OpId::OneHotFill
            | OpId::OneHotAs
            | OpId::Quantile
            | OpId::Percentile
            | OpId::VectorNorm
            | OpId::Normalize
            | OpId::CosineSimilarity
    ) {
        p.dim = Some(-1);
    }
    if matches!(id, OpId::PadWithSame | OpId::PadWithZeros)
        && (kwargs.contains("left")? || kwargs.contains("right")?)
    {
        p.padding.push((
            kwargs
                .get_item("left")?
                .ok_or_else(|| PyValueError::new_err("expected left"))?
                .extract()?,
            kwargs
                .get_item("right")?
                .ok_or_else(|| PyValueError::new_err("expected right"))?
                .extract()?,
        ));
    }
    for (key, v) in kwargs.iter() {
        let key = key.extract::<String>()?;
        if fields.contains(&key.as_str()) {
            match key.as_str() {
                "device" => {
                    device_from_name(v.extract()?)?;
                    continue;
                }
                "num_classes" | "samples" | "bins" | "max_len" | "steps" => {
                    p.n = v.extract()?;
                    continue;
                }
                "normalized_shape" | "sample_shape" => {
                    p.shape = v.extract()?;
                    continue;
                }
                "axis" => {
                    p.dim = v.extract()?;
                    continue;
                }
                "left" | "right" if id == OpId::Tensordot => {
                    if key == "left" {
                        p.source = v.extract()?;
                    } else {
                        p.destination = v.extract()?;
                    }
                    continue;
                }
                "range" if id == OpId::Histogram => continue,
                _ => {}
            }
        }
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
    obj.set_item("device", device_name(device))?;
    Ok(obj)
}

pub(super) fn spec_dict<'py>(py: Python<'py>, spec: &TensorSpec) -> PyResult<Bound<'py, PyDict>> {
    metadata(
        py,
        spec.dims().iter().copied().map(Some),
        spec.dtype,
        &spec.device,
    )
}

#[pymethods]
impl PyTensor {
    /// Return shape, dtype and device without reading tensor data.
    fn spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        spec_dict(py, self.inner.spec())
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
        Self::evaluate(py, op.parse().map_err(input_error)?, inputs, kwargs, true)
    }
}

impl PyTensor {
    pub(super) fn evaluate<'py>(
        py: Python<'py>,
        id: OpId,
        inputs: &Bound<'py, PyAny>,
        kwargs: Option<&Bound<'py, PyDict>>,
        check_backend: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut xs = inputs
            .try_iter()?
            .map(|value| operand(&value?))
            .collect::<PyResult<Vec<_>>>()?;
        let args = options(id, &mut xs, kwargs.unwrap_or(&PyDict::new(py)))?;
        let out = if check_backend {
            id.infer(&xs, &args)
        } else {
            id.primitive().abstract_eval(&xs, &args)
        }
        .map_err(input_error)?;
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
