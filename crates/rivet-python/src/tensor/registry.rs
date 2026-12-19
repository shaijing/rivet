use super::*;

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

fn info<'py>(py: Python<'py>, entry: rivet_core::OpInfo) -> PyResult<Bound<'py, PyDict>> {
    let def = entry.definition;
    let row = schema(py, def)?;
    row.set_item("name", def.name)?;
    row.set_item(
        "host_ffi_target",
        def.lowering.and_then(|r| r.host_ffi).map(|h| h.target),
    )?;
    row.set_item(
        "host_kernel",
        def.lowering.and_then(|r| r.host_ffi).map(|h| h.kernel),
    )?;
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
    row.set_item("has_kernel", entry.kernel.is_some())?;
    row.set_item("kernel_signature", entry.kernel.map(|k| k.signature.name()))?;
    row.set_item(
        "function_bound",
        entry.kernel.is_some_and(|k| k.function_bound),
    )?;
    row.set_item("uses_kernel_dispatch", def.uses_kernel_dispatch())?;
    Ok(row)
}

#[pymethods]
impl PyTensor {
    /// Inspect a definition, execution modes and device capabilities.
    #[staticmethod]
    #[pyo3(signature=(op, *, device="cpu"))]
    fn op_info<'py>(py: Python<'py>, op: &str, device: &str) -> PyResult<Bound<'py, PyDict>> {
        info(
            py,
            device_from_name(device)?.op_info(op.parse().map_err(input_error)?),
        )
    }

    /// Return registry entries in definition order, optionally filtered by dtype.
    #[staticmethod]
    #[pyo3(signature=(*, device="cpu", dtype=None))]
    fn op_registry<'py>(
        py: Python<'py>,
        device: &str,
        dtype: Option<&str>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        device_from_name(device)?
            .op_registry(dtype.map(dtype_from_name).transpose()?)
            .map(|entry| info(py, entry))
            .collect()
    }
    /// Versioned Host FFI symbols keyed by the canonical operation name.
    #[staticmethod]
    fn host_ffi_registry<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        for entry in rivet_core::HostFfiRegistration::all() {
            result.set_item(entry.id.name(), entry.target)?;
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

    /// Direct backend implementations in registry order, with their data dtypes.
    fn kernel_definitions(&self) -> Vec<(&'static str, Vec<&'static str>)> {
        self.inner
            .device()
            .kernels()
            .map(|k| {
                (
                    k.id.name(),
                    k.dtypes.iter().copied().map(DType::name).collect(),
                )
            })
            .collect()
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
