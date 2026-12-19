use crate::tensor::*;

pub(super) fn schema<'py>(
    py: Python<'py>,
    def: &rivet_core::Primitive,
) -> PyResult<Bound<'py, PyDict>> {
    let (min, max) = def.schema.inputs.bounds();
    let schema = PyDict::new(py);
    schema.set_item("family", def.family.name())?;
    schema.set_item("kind", def.kind.name())?;
    schema.set_item("method", def.method)?;
    schema.set_item("min_inputs", min)?;
    schema.set_item("max_inputs", max)?;
    schema.set_item("output", def.schema.output.name())?;
    schema.set_item("parameters", def.schema.parameters.to_vec())?;
    Ok(schema)
}

fn info<'py>(
    py: Python<'py>,
    entry: rivet_core::OpInfo,
    device: rivet_core::Device,
) -> PyResult<Bound<'py, PyDict>> {
    let def = entry.definition;
    let row = schema(py, def)?;
    row.set_item("name", def.name)?;
    row.set_item("param_kind", def.param_rule.kind().name())?;
    row.set_item("param_rule", def.param_rule.name())?;
    row.set_item("tensor_op", def.param_rule.tensor_op().map(|op| op.name()))?;
    let ffi = def.lowering.and_then(|r| r.vendor_ffi);
    let target = device.lowering_target();
    row.set_item(
        "vendor_ffi_target",
        ffi.and_then(|entry| target.and_then(|t| entry.target(t))),
    )?;
    row.set_item("vendor_kernel", ffi.and_then(|entry| entry.kernel))?;
    row.set_item(
        "shared_dtypes",
        def.lowering
            .map_or(&[][..], |r| r.shared_dtypes)
            .iter()
            .copied()
            .map(DType::name)
            .collect::<Vec<_>>(),
    )?;
    row.set_item("lowering_rule", def.lowering.map(|r| r.rule.name()))?;
    row.set_item("aliases", def.aliases.to_vec())?;
    row.set_item(
        "supported_dtypes",
        entry
            .supported_dtypes
            .iter()
            .copied()
            .map(DType::name)
            .collect::<Vec<_>>(),
    )?;
    Ok(row)
}

#[pymethods]
impl PyTensor {
    /// Inspect a definition, execution modes and device capabilities.
    #[staticmethod]
    #[pyo3(signature=(op, *, device="cpu"))]
    fn op_info<'py>(py: Python<'py>, op: &str, device: &str) -> PyResult<Bound<'py, PyDict>> {
        let device = device_from_name(device)?;
        info(py, device.op_info(op.parse().map_err(input_error)?), device)
    }

    /// Return registry entries in definition order, optionally filtered by dtype.
    #[staticmethod]
    #[pyo3(signature=(*, device="cpu", dtype=None))]
    fn op_registry<'py>(
        py: Python<'py>,
        device: &str,
        dtype: Option<&str>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let device = device_from_name(device)?;
        device
            .op_registry(dtype.map(dtype_from_name).transpose()?)
            .map(|entry| info(py, entry, device))
            .collect()
    }
    /// Versioned primitive symbols for a lowering target, in registry order.
    #[staticmethod]
    #[pyo3(signature=(*, target="cpu"))]
    fn vendor_ffi_registry<'py>(py: Python<'py>, target: &str) -> PyResult<Bound<'py, PyDict>> {
        let target = super::ir::lowering(target)?.target;
        let result = PyDict::new(py);
        for entry in rivet_core::VendorFfiRegistration::all() {
            if let Some(symbol) = entry.target(target) {
                result.set_item(entry.id.name(), symbol)?;
            }
        }
        Ok(result)
    }

    /// All registered operation names, independent of device and dtype.
    #[staticmethod]
    fn op_names() -> Vec<&'static str> {
        OpId::all().iter().map(|op| op.name()).collect()
    }

    /// Return (operation key, family, primary Rust method) in registry order.
    #[staticmethod]
    fn op_definitions() -> Vec<(&'static str, &'static str, &'static str)> {
        rivet_core::PRIMITIVES
            .iter()
            .map(|op| (op.name, op.family.name(), op.method))
            .collect()
    }

    /// Inspect the primary Rust signature without allocating a tensor.
    #[staticmethod]
    fn op_schema<'py>(py: Python<'py>, op: &str) -> PyResult<Bound<'py, PyDict>> {
        let def = op.parse::<OpId>().map_err(input_error)?.primitive();
        schema(py, def)
    }

    /// Check the tensor operand count, including the receiver.
    #[staticmethod]
    fn op_accepts_inputs(op: &str, count: usize) -> PyResult<bool> {
        let def = op.parse::<OpId>().map_err(input_error)?.primitive();
        Ok(def.schema.inputs.accepts(count))
    }

    /// Supported primary data types, including views and composites.
    fn supported_dtypes(&self, op: &str) -> PyResult<Vec<&'static str>> {
        let id = op.parse::<OpId>().map_err(input_error)?;
        Ok(self
            .inner
            .device()
            .supported_dtypes(id)
            .iter()
            .copied()
            .map(DType::name)
            .collect())
    }

    /// Registered operations supported on this device for the given or current dtype.
    #[pyo3(signature = (dtype=None))]
    fn supported_ops(&self, dtype: Option<&str>) -> PyResult<Vec<&'static str>> {
        let dtype = dtype
            .map(dtype_from_name)
            .transpose()?
            .unwrap_or_else(|| self.inner.dtype());
        Ok(self
            .inner
            .device()
            .supported_ops(dtype)
            .map(OpId::name)
            .collect())
    }

    /// Check operation support on this device for the specified or current data dtype.
    #[pyo3(signature = (op, dtype=None))]
    fn supports(&self, op: &str, dtype: Option<&str>) -> PyResult<bool> {
        let op = op.parse::<OpId>().map_err(input_error)?;
        let dtype = dtype
            .map(dtype_from_name)
            .transpose()?
            .unwrap_or_else(|| self.inner.dtype());
        Ok(self.inner.device().supports(op, dtype))
    }
}
