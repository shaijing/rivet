use pyo3::{exceptions::PyValueError, prelude::*};

use rivet_core::{TransformContext, TransformFrame, TransformKind};

/// Immutable snapshot of a transformation invocation.
#[pyclass(name = "TransformFrame", module = "rivet", frozen, eq)]
#[derive(PartialEq)]
pub(crate) struct PyTransformFrame(TransformFrame);

#[pymethods]
impl PyTransformFrame {
    #[getter]
    fn id(&self) -> u64 {
        self.0.id.get()
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.kind {
            TransformKind::Jet => "jet",
            TransformKind::Jvp => "jvp",
            TransformKind::Vjp => "vjp",
            TransformKind::Ir => "ir",
            TransformKind::Jit => "jit",
            TransformKind::Vmap => "vmap",
        }
    }
}

/// Synchronous, thread-local transformation scopes. A scope alone does not compute derivatives.
#[pyclass(name = "TransformContext", module = "rivet", frozen)]
pub(crate) struct PyTransformContext;

#[pymethods]
impl PyTransformContext {
    #[staticmethod]
    fn current() -> Option<PyTransformFrame> {
        TransformContext::current().map(PyTransformFrame)
    }

    #[staticmethod]
    fn depth() -> usize {
        TransformContext::depth()
    }

    /// Run the callback with a fresh frame and restore the previous context on exit.
    #[staticmethod]
    fn scope(kind: &str, run: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let kind = match kind {
            "jet" => TransformKind::Jet,
            "jvp" => TransformKind::Jvp,
            "vjp" => TransformKind::Vjp,
            "ir" => TransformKind::Ir,
            "jit" => TransformKind::Jit,
            "vmap" => TransformKind::Vmap,
            _ => {
                return Err(PyValueError::new_err(
                    "expected 'ir', 'jit', 'jet', 'jvp', 'vjp' or 'vmap'",
                ));
            }
        };
        TransformContext::scope(kind, || run.call0().map(Bound::unbind))
    }

    /// Run the callback with the innermost frame temporarily hidden.
    #[staticmethod]
    fn with_parent(run: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        TransformContext::with_parent(|| run.call0().map(Bound::unbind))
    }
}

#[pymethods]
impl super::PyTensor {
    /// Create a storage-free tensor from a spec inside an IR scope.
    #[staticmethod]
    fn abstract_tracer(spec: &Bound<'_, PyAny>) -> PyResult<Self> {
        let spec = super::inference::operand(spec)?;
        rivet_core::Tensor::abstract_tracer(spec)
            .map(Self::from)
            .map_err(super::input_error)
    }

    #[getter]
    fn ir_value_id(&self) -> Option<usize> {
        self.inner.ir_value_id()
    }

    #[getter]
    fn is_abstract(&self) -> bool {
        self.inner.is_abstract()
    }

    /// Hide one physical dimension in the active vmap scope.
    fn as_batch_tracer(&self, dim: usize) -> PyResult<Self> {
        self.inner
            .as_batch_tracer(dim)
            .map(Self::from)
            .map_err(super::input_error)
    }

    #[getter]
    fn batch_dim(&self) -> Option<usize> {
        self.inner.batch_dim()
    }

    /// Wrap this tensor in the current transform frame, preserving its view.
    fn as_tracer(&self) -> PyResult<Self> {
        self.inner
            .as_tracer()
            .map(Self::from)
            .map_err(super::input_error)
    }

    #[getter]
    fn is_tracer(&self) -> bool {
        self.inner.is_tracer()
    }

    #[getter]
    fn trace_frame(&self) -> Option<PyTransformFrame> {
        self.inner.trace_frame().map(PyTransformFrame)
    }

    /// Remove one current trace layer, preserving outer values.
    fn primal(&self) -> PyResult<Self> {
        self.inner
            .primal()
            .cloned()
            .map(Self::from)
            .map_err(super::input_error)
    }
}
