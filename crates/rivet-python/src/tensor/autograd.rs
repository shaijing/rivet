use super::*;
use crate::autograd::gradients::PyGradients;

#[pymethods]
impl PyTensor {
    /// Return a differentiable leaf sharing this tensor's immutable storage.
    fn require_grad(&self) -> PyResult<Self> {
        self.inner.require_grad().map(Self::from).map_err(to_py_err)
    }

    /// Promote float16 or bfloat16 data to an independent float32 leaf.
    fn require_grad_f32(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.require_grad_f32())
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[getter]
    fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }

    #[getter]
    fn is_leaf(&self) -> bool {
        self.inner.is_leaf()
    }

    /// Return an untracked tensor sharing this tensor's storage.
    fn detach(&self) -> Self {
        self.inner.detach().into()
    }

    /// Accumulate into reachable leaves, using a scalar one when seed is omitted.
    #[pyo3(signature = (seed=None,*,retain_graph=false))]
    fn backward(&self, py: Python<'_>, seed: Option<&Self>, retain_graph: bool) -> PyResult<()> {
        if retain_graph {
            return py
                .detach(|| {
                    rivet_core::autograd::backward_retain(&self.inner, seed.map(|s| &s.inner))
                })
                .map_err(to_py_err);
        }
        py.detach(|| match seed {
            Some(seed) => self.inner.backward_with(&seed.inner),
            None => self.inner.backward(),
        })
        .map_err(to_py_err)
    }

    /// Return gradients for reachable leaves without updating their slots.
    #[pyo3(signature = (seed=None))]
    fn gradients(&self, py: Python<'_>, seed: Option<&Self>) -> PyResult<PyGradients> {
        py.detach(|| match seed {
            Some(seed) => self.inner.gradients_with(&seed.inner),
            None => self.inner.gradients(),
        })
        .map(PyGradients::from)
        .map_err(to_py_err)
    }

    /// Read the current gradient snapshot, if this leaf has one.
    #[getter]
    fn grad(&self, py: Python<'_>) -> PyResult<Option<Self>> {
        py.detach(|| self.inner.grad())
            .map(|value| value.map(Self::from))
            .map_err(to_py_err)
    }

    /// Release this leaf's gradient without changing existing snapshots.
    fn zero_grad(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.zero_grad()).map_err(to_py_err)
    }

    /// Check availability of a backward rule on this device for the given dtype.
    #[pyo3(signature = (op, dtype=None, *, order=1))]
    fn supports_backward(&self, op: &str, dtype: Option<&str>, order: i64) -> PyResult<bool> {
        let op = op.parse::<BackendOp>().map_err(input_error)?;
        let dtype = dtype
            .map(dtype_from_name)
            .transpose()?
            .unwrap_or_else(|| self.inner.dtype());
        Ok(usize::try_from(order).is_ok_and(|n| self.inner.supports_backward_order(op, dtype, n)))
    }
}
