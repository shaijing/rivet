use super::*;
use rivet_core::Primitive;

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

    #[pyo3(signature=(inputs, **kwargs))]
    fn bind(
        &self,
        py: Python<'_>,
        inputs: Vec<PyRef<'_, PyTensor>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        PyTensor::bind(py, self.0, inputs, kwargs)
    }

    #[pyo3(signature=(dest, other=None, *others, **kwargs))]
    fn bind_exclusive(
        &self,
        py: Python<'_>,
        mut dest: PyRefMut<'_, PyExclusiveTensor>,
        other: Option<&Bound<'_, PyAny>>,
        others: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        dest.bind(py, self.0, other, others, kwargs)
    }

    /// Execute run() eagerly and return its result and top-level operation names.
    #[staticmethod]
    fn record(run: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Vec<&'static str>)> {
        let (result, calls) = Primitive::record(|| run.call0());
        Ok((
            result?.unbind(),
            calls.into_iter().map(OpId::name).collect(),
        ))
    }
}
