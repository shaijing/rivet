//! Structured bindings. All derivative evaluation and numerical validation
//! happen in rivet-core. Reacquire the GIL only to call Python or build trees.
use super::custom::{Owners, Retained};
use super::tree::{PyTreeSpec, Tree, tree_flatten};
use crate::{error::to_py_err as core_error, tensor::PyTensor};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::PyValueError,
    prelude::*,
    types::PyTuple,
};
use rivet_core::{
    Tensor,
    autograd::{
        Linearization, SymbolicLinearization, Tangent, TransformError, try_directional_many,
        try_hessian_operator_many, try_hessian_outputs, try_hvp_many, try_jacfwd_many,
        try_jacobian_operator_many, try_jacrev_many, try_linearize_many,
        try_linearize_symbolic_many,
    },
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTreeSpec>()?;
    m.add_function(wrap_pyfunction!(sgd_step, m)?)?;
    m.add_class::<PyLinearization>()?;
    m.add_class::<PySymbolicLinearization>()?;
    m.add_class::<PyTangent>()?;
    m.add_function(wrap_pyfunction!(_linearize_symbolic, m)?)?;
    m.add_class::<PyJvpStats>()?;
    m.add_function(wrap_pyfunction!(tree_flatten, m)?)?;
    m.add_function(wrap_pyfunction!(_hvp, m)?)?;
    m.add_function(wrap_pyfunction!(_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(_jacrev, m)?)?;
    m.add_function(wrap_pyfunction!(_jacfwd, m)?)?;
    m.add_function(wrap_pyfunction!(_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(_directional_derivative, m)?)?;
    m.add_function(wrap_pyfunction!(_jacobian_operator, m)?)?;
    m.add_function(wrap_pyfunction!(_hessian_operator, m)?)?;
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
        if xs.is_empty() && !input.empty_container() {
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
            if leaves.is_empty() && !spec.as_ref().is_some_and(Tree::empty_container) {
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
    let mut output = None;
    let blocks = py
        .detach(|| try_hessian_outputs(|p| f.vector(p, &mut output), &xs, chunk_size, max_bytes))
        .map_err(error)?;
    let mut blocks = blocks.into_iter();
    output
        .expect("successful callback")
        .map(py, false, &mut || {
            f.matrix(py, &f.input, blocks.next().expect("one matrix per output"))
        })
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
    let (ys, dy) = py.detach(|| {
        let (ys, linear) = try_linearize_many(|p| f.vector(p, &mut output), &xs).map_err(error)?;
        let dy = linear
            .apply(&vs)
            .map_err(|e| f.input.seed_error(e, &linear.input_specs(), &vs))?;
        Ok::<_, PyErr>((ys, dy))
    })?;
    let output = output.expect("successful callback");
    Ok((
        output.rebuild(py, &mut ys.into_iter())?,
        output.derivatives(py, dy)?,
    ))
}

#[pyfunction]
fn _directional_derivative(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
    directions: &Bound<'_, PyTuple>,
) -> PyResult<Py<PyAny>> {
    let (f, xs) = Function::new(f, params)?;
    let mut vs = Vec::with_capacity(directions.len());
    for direction in directions.iter() {
        let mut leaves = Vec::with_capacity(xs.len());
        f.input.seeds(&direction, &mut leaves)?;
        vs.push(leaves);
    }
    let mut output = None;
    let result = py
        .detach(|| try_directional_many(|p| f.vector(p, &mut output), &xs, &vs))
        .map_err(error)?;
    output.expect("successful callback").derivatives(py, result)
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
    inner: super::Handle<Retained<Linearization>>,
    input: Tree,
    // A Hessian maps the parameter tree to itself. Reuse its existing
    // structure rather than retaining a duplicate of every static field.
    output: Option<Tree>,
}

impl PyLinearization {
    fn output(&self) -> &Tree {
        match (&self.output, &self.input) {
            (Some(tree), _) => tree,
            (None, Tree::Tuple(args)) if args.len() == 1 => &args[0],
            (None, input) => input,
        }
    }
}

#[pymethods]
impl PyLinearization {
    #[getter]
    fn input_specs(&self) -> PyResult<Vec<super::ir::PyTensorSpec>> {
        Ok(self
            .inner
            .get(false)?
            .input_specs()
            .into_iter()
            .map(|inner| super::ir::PyTensorSpec { inner })
            .collect())
    }
    #[getter]
    fn output_specs(&self) -> PyResult<Vec<super::ir::PyTensorSpec>> {
        Ok(self
            .inner
            .get(false)?
            .output_specs()
            .into_iter()
            .map(|inner| super::ir::PyTensorSpec { inner })
            .collect())
    }
    #[getter]
    fn batch_restriction(&self) -> PyResult<Option<String>> {
        Ok(self.inner.get(false)?.batch_restriction())
    }
    fn _check_linear(&self) -> PyResult<()> {
        self.inner.get(false)?.check_linear().map_err(core_error)
    }

    fn verified(&self, py: Python<'_>) -> PyResult<super::ir::linear::PyLinearMap> {
        let inner = self.inner.get(false)?;
        let map = py.detach(|| inner.verified()).map_err(core_error)?;
        Ok(super::ir::linear::PyLinearMap::new(
            map,
            self.input.copy(py, false),
            self.output().copy(py, false),
        ))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(handle) = self.inner.snapshot() {
            handle.traverse(&visit)?
        }
        self.input.traverse(&visit)?;
        if let Some(output) = &self.output {
            output.traverse(&visit)?;
        }
        Ok(())
    }

    #[pyo3(signature=(*tangents))]
    fn apply_with_stats(
        &self,
        py: Python<'_>,
        tangents: &Bound<'_, PyTuple>,
    ) -> PyResult<(Py<PyAny>, PyJvpStats)> {
        let inner = self.inner.get(false)?;
        let mut vs = Vec::new();
        self.input.seeds(tangents.as_any(), &mut vs)?;
        let (result, stats) = py
            .detach(|| inner.apply_with_stats(&vs))
            .map_err(|e| self.input.seed_error(e, &inner.input_specs(), &vs))?;
        Ok((
            self.output().derivatives(py, result)?,
            PyJvpStats {
                direct: stats.direct,
                local_transposes: stats.local_transposes,
                basis_rows: stats.basis_rows,
            },
        ))
    }

    /// Apply the transpose to an output cotangent tree.
    fn transpose(&self, py: Python<'_>, cotangent: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let inner = self.inner.get(false)?;
        let mut seeds = Vec::new();
        self.output().seeds(cotangent, &mut seeds)?;
        let result = py
            .detach(|| inner.transpose(&seeds))
            .map_err(|e| self.output().seed_error(e, &inner.output_specs(), &seeds))?;
        self.input.derivatives(py, result)
    }

    #[pyo3(signature=(*tangents))]
    fn apply_once(&self, py: Python<'_>, tangents: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let inner = self.inner.get(true)?;
        let mut vs = Vec::new();
        self.input.seeds(tangents.as_any(), &mut vs)?;
        let result = py
            .detach(|| inner.apply(&vs))
            .map_err(|e| self.input.seed_error(e, &inner.input_specs(), &vs))?;
        self.output().derivatives(py, result)
    }

    #[pyo3(signature=(*tangents))]
    fn apply(&self, py: Python<'_>, tangents: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.__call__(py, tangents)
    }

    #[pyo3(signature=(*tangents))]
    fn __call__(&self, py: Python<'_>, tangents: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let inner = self.inner.get(false)?;
        let mut vs = Vec::new();
        self.input.seeds(tangents.as_any(), &mut vs)?;
        let result = py
            .detach(|| inner.apply(&vs))
            .map_err(|e| self.input.seed_error(e, &inner.input_specs(), &vs))?;
        self.output().derivatives(py, result)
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
    let mut owners = Owners::default();
    let (ys, inner) = py
        .detach(|| try_linearize_many(|p| owners.capture(p, || f.vector(p, &mut output)), &xs))
        .map_err(error)?;
    let output = output.expect("successful callback");
    Ok((
        output.rebuild(py, &mut ys.into_iter())?,
        PyLinearization {
            inner: super::Handle::new(owners.retain(inner)),
            input: f.input,
            output: Some(output),
        },
    ))
}

#[pyfunction]
fn _jacobian_operator(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
) -> PyResult<PyLinearization> {
    let (f, xs) = Function::new(f, params)?;
    let mut output = None;
    let mut owners = Owners::default();
    let inner = py
        .detach(|| {
            try_jacobian_operator_many(|p| owners.capture(p, || f.vector(p, &mut output)), &xs)
        })
        .map_err(error)?;
    Ok(PyLinearization {
        inner: super::Handle::new(owners.retain(inner)),
        input: f.input,
        output: Some(output.expect("successful callback")),
    })
}

#[pyfunction]
fn _hessian_operator(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
) -> PyResult<PyLinearization> {
    let (f, xs) = Function::new(f, params)?;
    let mut owners = Owners::default();
    let inner = py
        .detach(|| try_hessian_operator_many(|p| owners.capture(p, || f.scalar(p)), &xs))
        .map_err(error)?;
    Ok(PyLinearization {
        inner: super::Handle::new(owners.retain(inner)),
        input: f.input,
        output: None,
    })
}

/// Symbolic derivative leaves. Concrete derivatives are ordinary Tensors.
#[pyclass(name = "Tangent", module = "rivet.autograd", frozen, eq, hash)]
#[derive(PartialEq, Eq, Hash)]
pub(super) enum PyTangent {
    Zero,
    NoTangent,
    Unused,
}

pub(super) fn symbolic_leaf(value: &Bound<'_, PyAny>) -> PyResult<Tangent> {
    if let Ok(tensor) = value.cast::<PyTensor>() {
        return Ok(Tangent::Value(tensor.get().inner.clone()));
    }
    Ok(match value.cast::<PyTangent>()?.get() {
        PyTangent::Zero => Tangent::Zero,
        PyTangent::NoTangent => Tangent::NoTangent,
        PyTangent::Unused => Tangent::Unused,
    })
}

pub(super) fn symbolic_tree(
    py: Python<'_>,
    tree: &Tree,
    values: Vec<Tangent>,
) -> PyResult<Py<PyAny>> {
    let mut leaves = values.into_iter();
    let result = tree.map(py, false, &mut || {
        // Return the canonical class attributes so users can pattern-match
        // markers by identity without allocating a Python object per zero.
        let name = match leaves.next() {
            Some(Tangent::Value(t)) => return Ok(Py::new(py, PyTensor::from(t))?.into_any()),
            Some(Tangent::Zero) => "Zero",
            Some(Tangent::NoTangent) => "NoTangent",
            Some(Tangent::Unused) => "Unused",
            None => return Err(PyValueError::new_err("missing tangent leaf")),
        };
        Ok(py.get_type::<PyTangent>().getattr(name)?.unbind())
    })?;
    if leaves.len() != 0 {
        return Err(PyValueError::new_err("extra tangent leaves"));
    }
    Ok(result)
}

/// Reusable tangent and cotangent maps preserving symbolic zeros.
#[pyclass(name = "SymbolicLinearization", module = "rivet.autograd", frozen)]
struct PySymbolicLinearization {
    inner: Retained<SymbolicLinearization>,
    input: Tree,
    output: Tree,
}

#[pymethods]
impl PySymbolicLinearization {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.inner.traverse(&visit)?;
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }

    #[pyo3(signature=(*directions))]
    fn __call__(&self, py: Python<'_>, directions: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut vs = Vec::new();
        self.input
            .seeds_with(directions.as_any(), &mut vs, symbolic_leaf)?;
        let result = py.detach(|| self.inner.apply(&vs)).map_err(core_error)?;
        symbolic_tree(py, &self.output, result)
    }

    /// Return a tuple of cotangent trees, one per positional primal.
    fn transpose(&self, py: Python<'_>, cotangent: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let mut seeds = Vec::new();
        self.output
            .seeds_with(cotangent, &mut seeds, symbolic_leaf)?;
        let result = py
            .detach(|| self.inner.transpose(&seeds))
            .map_err(core_error)?;
        symbolic_tree(py, &self.input, result)
    }
}

#[pyfunction]
fn _linearize_symbolic(
    py: Python<'_>,
    f: Py<PyAny>,
    params: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, PySymbolicLinearization)> {
    let (f, xs) = Function::new(f, params)?;
    let mut output = None;
    let mut owners = Owners::default();
    let (ys, inner) = py
        .detach(|| {
            try_linearize_symbolic_many(|p| owners.capture(p, || f.vector(p, &mut output)), &xs)
        })
        .map_err(error)?;
    let output = output.expect("successful callback");
    Ok((
        output.rebuild(py, &mut ys.into_iter())?,
        PySymbolicLinearization {
            inner: owners.retain(inner),
            input: f.input,
            output,
        },
    ))
}

/// Pure SGD with coupled weight decay. Return (parameters, velocity).
#[pyfunction]
#[pyo3(signature=(params,gradients,learning_rate,*,velocity=None,momentum=None,weight_decay=None))]
fn sgd_step(
    py: Python<'_>,
    params: &Bound<'_, PyAny>,
    gradients: &Bound<'_, PyAny>,
    learning_rate: &PyTensor,
    velocity: Option<&Bound<'_, PyAny>>,
    momentum: Option<&PyTensor>,
    weight_decay: Option<&PyTensor>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let mut xs = Vec::new();
    let tree = Tree::primal(params, &mut xs)?;
    let mut gs = Vec::with_capacity(xs.len());
    tree.seeds(gradients, &mut gs)?;
    let mut vs = Vec::new();
    if let Some(v) = velocity {
        tree.seeds(v, &mut vs)?;
    }
    let buffers = velocity.map(|_| vs.as_slice());
    let lr = &learning_rate.inner;
    let mu = momentum.map(|t| &t.inner);
    let decay = weight_decay.map(|t| &t.inner);
    let (next, velocity) = py
        .detach(|| rivet_core::autograd::sgd_step_many(&xs, &gs, lr, buffers, mu, decay))
        .map_err(|e| error(TransformError::Core(e)))?;
    Ok((
        tree.rebuild(py, &mut next.into_iter())?,
        tree.derivatives(py, velocity)?,
    ))
}
