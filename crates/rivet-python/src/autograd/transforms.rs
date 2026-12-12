//! Structured bindings. All derivative evaluation and numerical validation
//! happen in rivet-core. Reacquire the GIL only to call Python or build trees.
use super::tree::{PyTreeSpec, Tree, tree_flatten};
use crate::{error::to_py_err as core_error, tensor::PyTensor};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};
use rivet_core::{
    Tensor,
    autograd::{
        Linearization, TransformError, try_hessian_many, try_hvp_many, try_jacfwd_many,
        try_jacrev_many, try_jvp_many, try_linearize_many,
    },
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTreeSpec>()?;
    m.add_class::<PyLinearization>()?;
    m.add_class::<PyJvpStats>()?;
    m.add_function(wrap_pyfunction!(tree_flatten, m)?)?;
    m.add_function(wrap_pyfunction!(_hvp, m)?)?;
    m.add_function(wrap_pyfunction!(_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(_jacrev, m)?)?;
    m.add_function(wrap_pyfunction!(_jacfwd, m)?)?;
    m.add_function(wrap_pyfunction!(_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(_linearize, m)?)
}

fn error(e: TransformError<PyErr>) -> PyErr {
    match e {
        TransformError::Callback(e) => e,
        TransformError::Core(e @ rivet_core::Error::InvalidArgument { .. }) => {
            PyValueError::new_err(e.to_string())
        }
        TransformError::Core(e) => core_error(e),
    }
}

struct Function {
    input: Tree,
    f: Py<PyAny>,
}

impl Function {
    fn new(f: Py<PyAny>, params: &Bound<'_, PyAny>) -> PyResult<(Self, Vec<Tensor>)> {
        let mut xs = Vec::new();
        let input = Tree::primal(params, &mut xs)?;
        if xs.is_empty() {
            return Err(PyValueError::new_err(
                "expected at least one Tensor parameter",
            ));
        }
        Ok((Self { input, f }, xs))
    }

    fn call<'py>(&self, py: Python<'py>, xs: &[Tensor]) -> PyResult<Bound<'py, PyAny>> {
        let params = self.input.rebuild(py, &mut xs.iter().cloned())?;
        self.f.bind(py).call1((params,))
    }

    fn scalar(&self, xs: &[Tensor]) -> PyResult<Tensor> {
        Python::attach(|py| Ok(self.call(py, xs)?.cast::<PyTensor>()?.get().inner.clone()))
    }

    fn vector(&self, xs: &[Tensor], spec: &mut Option<Tree>) -> PyResult<Vec<Tensor>> {
        Python::attach(|py| {
            let result = self.call(py, xs)?;
            let mut leaves = Vec::new();
            *spec = Some(Tree::primal(&result, &mut leaves)?);
            if leaves.is_empty() {
                return Err(PyValueError::new_err(
                    "expected a result with at least one Tensor leaf",
                ));
            }
            Ok(leaves)
        })
    }

    fn matrix(
        &self,
        py: Python<'_>,
        output: &Tree,
        blocks: Vec<Vec<Tensor>>,
    ) -> PyResult<Py<PyAny>> {
        let mut rows = blocks.into_iter();
        output.map(py, false, &mut || {
            self.input
                .derivatives(py, rows.next().expect("one block row per output tensor"))
        })
    }
}

#[pyfunction]
fn _hvp(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
    tangents: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let (f, xs) = Function::new(f, params)?;
    let mut vs = Vec::with_capacity(xs.len());
    f.input.seeds(tangents, &mut vs)?;
    let values = py
        .detach(|| try_hvp_many(|p| f.scalar(p), &xs, &vs))
        .map_err(error)?;
    f.input.derivatives(py, values)
}

#[pyfunction]
fn _hessian(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
    chunk_size: usize,
    max_bytes: usize,
) -> PyResult<Py<PyAny>> {
    let (f, xs) = Function::new(f, params)?;
    let blocks = py
        .detach(|| try_hessian_many(|p| f.scalar(p), &xs, chunk_size, max_bytes))
        .map_err(error)?;
    f.matrix(py, &f.input, blocks)
}

fn jacobian(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
    chunk_size: usize,
    forward: bool,
) -> PyResult<Py<PyAny>> {
    let (f, xs) = Function::new(f, params)?;
    let mut output = None;
    let blocks = py
        .detach(|| {
            let callback = |p: &[Tensor]| f.vector(p, &mut output);
            if forward {
                try_jacfwd_many(callback, &xs, chunk_size)
            } else {
                try_jacrev_many(callback, &xs, chunk_size)
            }
        })
        .map_err(error)?;
    f.matrix(py, &output.expect("successful callback"), blocks)
}

#[pyfunction]
fn _jacrev(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
    chunk_size: usize,
) -> PyResult<Py<PyAny>> {
    jacobian(py, f, params, chunk_size, false)
}
#[pyfunction]
fn _jacfwd(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
    chunk_size: usize,
) -> PyResult<Py<PyAny>> {
    jacobian(py, f, params, chunk_size, true)
}

#[pyfunction]
fn _jvp(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
    tangents: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (f, xs) = Function::new(f, params)?;
    let mut vs = Vec::with_capacity(xs.len());
    f.input.seeds(tangents, &mut vs)?;
    let mut output = None;
    let (ys, dy) = py
        .detach(|| try_jvp_many(|p| f.vector(p, &mut output), &xs, &vs))
        .map_err(error)?;
    let output = output.expect("successful callback");
    Ok((
        output.rebuild(py, &mut ys.into_iter())?,
        output.derivatives(py, dy)?,
    ))
}

/// Per-sweep diagnostics from the Rust forward interpreter.
#[pyclass(name = "JvpStats", module = "rivet.autograd", frozen, get_all)]
struct PyJvpStats {
    direct: usize,
    local_transposes: Vec<&'static str>,
    basis_rows: usize,
}

/// Reusable tangent map at fixed parameter values.
#[pyclass(name = "Linearization", module = "rivet.autograd", frozen)]
struct PyLinearization {
    inner: Linearization,
    input: Tree,
    output: Tree,
}

#[pymethods]
impl PyLinearization {
    #[pyo3(signature=(*tangents))]
    fn apply_with_stats(
        &self,
        py: Python<'_>,
        tangents: &Bound<'_, PyTuple>,
    ) -> PyResult<(Py<PyAny>, PyJvpStats)> {
        let mut vs = Vec::new();
        self.input.seeds(tangents.as_any(), &mut vs)?;
        let (result, stats) = py
            .detach(|| self.inner.apply_with_stats(&vs))
            .map_err(core_error)?;
        Ok((
            self.output.derivatives(py, result)?,
            PyJvpStats {
                direct: stats.direct,
                local_transposes: stats.local_transposes,
                basis_rows: stats.basis_rows,
            },
        ))
    }

    /// Apply the transpose to an output cotangent tree.
    fn transpose(&self, py: Python<'_>, cotangent: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let mut seeds = Vec::new();
        self.output.seeds(cotangent, &mut seeds)?;
        let result = py
            .detach(|| self.inner.transpose(&seeds))
            .map_err(core_error)?;
        self.input.derivatives(py, result)
    }

    #[pyo3(signature=(*tangents))]
    fn __call__(&self, py: Python<'_>, tangents: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut vs = Vec::new();
        self.input.seeds(tangents.as_any(), &mut vs)?;
        let result = py.detach(|| self.inner.apply(&vs)).map_err(core_error)?;
        self.output.derivatives(py, result)
    }
}

#[pyfunction]
fn _linearize(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, PyLinearization)> {
    let (f, xs) = Function::new(f, params)?;
    let mut output = None;
    let (ys, inner) = py
        .detach(|| try_linearize_many(|p| f.vector(p, &mut output), &xs))
        .map_err(error)?;
    let output = output.expect("successful callback");
    Ok((
        output.rebuild(py, &mut ys.into_iter())?,
        PyLinearization {
            inner,
            input: f.input,
            output,
        },
    ))
}
