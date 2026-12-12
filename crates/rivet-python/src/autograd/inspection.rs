//! Immutable Python views of owned Rust graph descriptions.
use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};
use rivet_core::{
    TensorId,
    autograd::{Graph, GraphNode, graph as inspect},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGraph>()?;
    m.add_class::<PyGraphNode>()?;
    m.add_function(wrap_pyfunction!(graph, m)?)
}

#[pyclass(name = "GraphNode", module = "rivet.autograd", frozen)]
struct PyGraphNode(GraphNode);

#[pymethods]
impl PyGraphNode {
    #[getter]
    fn id(&self) -> u64 {
        self.0.id.as_u64()
    }
    #[getter]
    fn op(&self) -> &'static str {
        self.0.op
    }
    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.inputs.iter().map(|id| id.map(TensorId::as_u64)))
    }
    #[getter]
    fn layer(&self) -> u64 {
        self.0.layer
    }
    #[getter]
    fn parent_layer(&self) -> u64 {
        self.0.parent_layer
    }
    #[getter]
    fn outer(&self) -> Option<u64> {
        self.0.outer.map(TensorId::as_u64)
    }
    #[getter]
    fn snapshot_bytes(&self) -> usize {
        self.0.snapshot_bytes
    }
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.0
            .shape
            .as_ref()
            .map(|s| PyTuple::new(py, s.dims()))
            .transpose()
    }
    #[getter]
    fn dtype(&self) -> Option<&'static str> {
        self.0.dtype.map(|t| t.name())
    }
}

#[pyclass(name = "Graph", module = "rivet.autograd", frozen)]
struct PyGraph(Graph);

#[pymethods]
impl PyGraph {
    #[getter]
    fn roots<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.roots().iter().map(|id| id.as_u64()))
    }
    #[getter]
    fn nodes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.nodes().iter().cloned().map(PyGraphNode))
    }
    fn to_json(&self, py: Python<'_>) -> String {
        py.detach(|| self.0.to_json())
    }
    fn to_dot(&self, py: Python<'_>) -> String {
        py.detach(|| self.0.to_dot())
    }
}

#[pymethods]
impl PyTensor {
    /// Return an owned, immutable description of this tensor's graph.
    fn graph(&self, py: Python<'_>) -> PyResult<PyGraph> {
        py.detach(|| self.inner.graph())
            .map(PyGraph)
            .map_err(to_py_err)
    }
}

/// Inspect one tensor or a sequence of roots without running backward.
#[pyfunction]
fn graph(py: Python<'_>, outputs: &Bound<'_, PyAny>) -> PyResult<PyGraph> {
    if let Ok(t) = outputs.cast::<PyTensor>() {
        return t.get().graph(py);
    }
    let inputs = outputs
        .extract::<Vec<PyRef<'_, PyTensor>>>()?
        .into_iter()
        .map(|x| x.inner.clone())
        .collect::<Vec<_>>();
    if inputs.is_empty() {
        return Err(PyValueError::new_err("graph expects at least one output"));
    }
    py.detach(|| inspect(&inputs))
        .map(PyGraph)
        .map_err(to_py_err)
}
