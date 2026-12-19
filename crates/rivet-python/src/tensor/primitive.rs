use crate::tensor::*;

/// A logical operation resolved from the static Rust registry.
#[pyclass(name = "Primitive", module = "rivet", frozen)]
pub(crate) struct PyPrimitive(OpId);

#[pymethods]
impl PyPrimitive {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        name.parse().map(Self).map_err(input_error)
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }

    #[getter]
    fn ir_kind(&self) -> &'static str {
        self.0.primitive().ir_kind.name()
    }

    /// Static policy of a direct IR operation, if registered.
    #[getter]
    fn lowering_rule(&self) -> Option<&'static str> {
        self.0.primitive().lowering.map(|r| r.rule.name())
    }

    /// Resolve the IR strategy using the first input dtype.
    #[pyo3(signature=(*,target="cpu",dtype="float32",eager=false))]
    fn lowering_strategy(
        &self,
        target: &str,
        dtype: &str,
        eager: bool,
    ) -> PyResult<Option<&'static str>> {
        Ok(self
            .0
            .primitive()
            .lowering_strategy(super::ir::lowering(target)?, dtype_from_name(dtype)?, eager)
            .map(|s| s.name()))
    }

    /// Resolve the strategy and exact PJRT callback symbol together.
    #[pyo3(signature=(*,target="cpu",dtype="float32",eager=false))]
    fn lowering_plan<'py>(
        &self,
        py: Python<'py>,
        target: &str,
        dtype: &str,
        eager: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(plan) = self.0.primitive().lowering_plan(
            super::ir::lowering(target)?,
            dtype_from_name(dtype)?,
            eager,
        ) else {
            return Ok(None);
        };
        let result = PyDict::new(py);
        result.set_item("strategy", plan.strategy().name())?;
        result.set_item("ffi_target", plan.ffi_target())?;
        Ok(Some(result))
    }

    #[getter]
    fn param_kind(&self) -> &'static str {
        self.0.primitive().param_rule.kind().name()
    }

    #[getter]
    fn param_rule(&self) -> &'static str {
        self.0.primitive().param_rule.name()
    }

    #[getter]
    fn tensor_op(&self) -> Option<&'static str> {
        self.0
            .primitive()
            .param_rule
            .tensor_op()
            .map(|op| op.name())
    }

    #[getter]
    fn batch_kind(&self) -> &'static str {
        self.0.primitive().batch_kind.name()
    }

    #[getter]
    fn jet_kind(&self) -> &'static str {
        self.0.primitive().jet_kind.name()
    }

    #[getter]
    fn jvp_kind(&self) -> &'static str {
        self.0.primitive().jvp_kind.name()
    }

    #[getter]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        registry::schema(py, self.0.primitive())
    }

    #[pyo3(signature=(inputs, **kwargs))]
    fn abstract_eval<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        PyTensor::evaluate(py, self.0, inputs, kwargs, false)
    }

    #[pyo3(signature=(inputs, **kwargs))]
    fn infer<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        PyTensor::evaluate(py, self.0, inputs, kwargs, true)
    }
}
