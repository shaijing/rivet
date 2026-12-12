//! Python container handling for functional VJPs. Only a Rust tree descriptor
//! survives the callback, never its callable or mutable output containers.
use super::{
    custom::{Owners, Retained},
    tree::Tree,
};
use crate::{error::to_py_err as core_error, tensor::PyTensor};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rivet_core::{
    Tensor,
    autograd::{MultiPullback, Pullback, TransformError, try_vjp_leaves},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPullback>()?;
    m.add_function(wrap_pyfunction!(vjp, m)?)
}

fn wrap(py: Python<'_>, value: Tensor) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyTensor::from(value))?.into_any())
}

enum Inner {
    Single(Pullback),
    Many {
        pullback: MultiPullback,
        input: Tree,
        output: Tree,
        count: usize,
    },
}

/// A reusable vector-Jacobian product with a fixed output structure.
#[pyclass(name = "Pullback", module = "rivet.autograd", frozen)]
struct PyPullback(super::Handle<Retained<Inner>>);

#[pymethods]
impl PyPullback {
    #[getter]
    fn batch_restriction(&self) -> PyResult<Option<String>> {
        Ok(match &**self.0.get(false)? {
            Inner::Single(pb) => pb.batch_restriction(),
            Inner::Many { pullback, .. } => pullback.batch_restriction(),
        })
    }
    #[getter]
    fn seed_specs(&self) -> PyResult<Vec<super::ir::PyTensorSpec>> {
        let specs = match &**self.0.get(false)? {
            Inner::Single(pb) => pb.seed_specs(),
            Inner::Many { pullback, .. } => pullback.seed_specs(),
        };
        Ok(specs
            .into_iter()
            .map(|inner| super::ir::PyTensorSpec { inner })
            .collect())
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(handle) = self.0.snapshot() {
            handle.traverse(&visit)?;
            if let Inner::Many { input, output, .. } = &**handle {
                input.traverse(&visit)?;
                output.traverse(&visit)?;
            }
        }
        Ok(())
    }

    /// Match each output tensor with a seed of the same shape, dtype and device.
    fn __call__(&self, py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.apply(py, seed)
    }

    fn apply(&self, py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.0.get(false)?.evaluate(py, seed)
    }

    fn apply_once(&self, py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.0.get(true)?.evaluate(py, seed)
    }

    /// Apply the pullback to a batch of seeds. Every seed tensor has a new
    /// leading batch dimension, shared by all leaves. The default block is 16.
    #[pyo3(signature=(seeds, *, chunk_size=None))]
    fn batched(
        &self,
        py: Python<'_>,
        seeds: &Bound<'_, PyAny>,
        chunk_size: Option<isize>,
    ) -> PyResult<Py<PyAny>> {
        let chunk_size = usize::try_from(chunk_size.unwrap_or(16))
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| PyValueError::new_err("chunk_size must be positive"))?;
        match &**self.0.get(false)? {
            Inner::Single(pb) => {
                let seeds = seeds.cast::<PyTensor>()?.get();
                wrap(
                    py,
                    py.detach(|| pb.apply_batched(&seeds.inner, chunk_size))
                        .map_err(core_error)?,
                )
            }
            Inner::Many {
                pullback,
                input,
                output,
                count,
            } => {
                let mut flat = Vec::with_capacity(*count);
                output.seeds(seeds, &mut flat)?;
                input.derivatives(
                    py,
                    py.detach(|| pullback.apply_batched(&flat, chunk_size))
                        .map_err(|e| output.seed_error(e, &pullback.seed_specs(), &flat))?,
                )
            }
        }
    }

    /// Apply seed one to a single rank-zero Tensor output.
    fn apply_scalar(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &**self.0.get(false)? {
            Inner::Single(pb) => wrap(py, py.detach(|| pb.apply_scalar()).map_err(core_error)?),
            Inner::Many {
                pullback,
                input,
                output: Tree::Tensor,
                ..
            } => input.derivatives(
                py,
                py.detach(|| pullback.apply_scalar()).map_err(core_error)?,
            ),
            Inner::Many { .. } => Err(PyValueError::new_err(
                "apply_scalar requires one scalar Tensor output, structured outputs need explicit seeds",
            )),
        }
    }
}

/// Run f(x, *args) once. The pullback accepts the same tuple, list and
/// string-keyed dict structure as the output, with Tensor seeds at the leaves.
/// Restore each input tree, returning a tuple for multiple input arguments.
#[pyfunction(signature=(f,x,*args))]
fn vjp(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    args: &Bound<'_, PyTuple>,
) -> PyResult<(Py<PyAny>, PyPullback)> {
    let mut many;
    let (input, inputs) = if args.is_empty()
        && let Ok(t) = x.cast::<PyTensor>()
    {
        (Tree::Tensor, std::slice::from_ref(&t.get().inner))
    } else {
        many = Vec::with_capacity(1 + args.len());
        let mut argument = |value: &Bound<'_, PyAny>| {
            let before = many.len();
            let spec = Tree::primal(value, &mut many)?;
            if before == many.len() && !spec.empty_container() {
                return Err(PyTypeError::new_err(
                    "each vjp input must contain at least one Tensor",
                ));
            }
            Ok(spec)
        };
        let first = argument(x)?;
        let input = if args.is_empty() {
            first
        } else {
            let mut fields = Vec::with_capacity(1 + args.len());
            fields.push(first);
            for value in args {
                fields.push(argument(&value)?);
            }
            Tree::Tuple(fields)
        };
        (input, many.as_slice())
    };
    let mut output = Tree::Tensor;
    let mut owners = Owners::default();
    let (values, pullback) = try_vjp_leaves(
        |xs| {
            owners.capture(xs, || -> PyResult<_> {
                let result = if matches!(input, Tree::Tensor) {
                    f.call1((PyTensor::from(xs[0].clone()),))?
                } else {
                    let params = input.rebuild(py, &mut xs.iter().cloned())?;
                    if args.is_empty() {
                        f.call1((params,))?
                    } else {
                        f.call1(params.bind(py).cast::<PyTuple>()?)?
                    }
                };
                let mut leaves = Vec::new();
                output = Tree::extract(&result, &mut leaves, &mut Vec::new())?;
                Ok(leaves)
            })
        },
        inputs,
    )
    .map_err(|e| match e {
        TransformError::Core(e) => core_error(e),
        TransformError::Callback(e) => e,
    })?;
    let count = values.len();
    let result = output.rebuild(py, &mut values.into_iter())?;
    let inner = if matches!(input, Tree::Tensor) && matches!(output, Tree::Tensor) {
        Inner::Single(pullback.into_single().map_err(core_error)?)
    } else {
        Inner::Many {
            pullback,
            input,
            output,
            count,
        }
    };
    Ok((result, PyPullback(super::Handle::new(owners.retain(inner)))))
}

impl Inner {
    fn evaluate(&self, py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match self {
            Inner::Single(pb) => {
                let seed = seed.cast::<PyTensor>()?.get();
                wrap(py, py.detach(|| pb.apply(&seed.inner)).map_err(core_error)?)
            }
            Inner::Many {
                pullback,
                input,
                output,
                count,
            } => {
                let mut seeds = Vec::with_capacity(*count);
                output.seeds(seed, &mut seeds)?;
                input.derivatives(
                    py,
                    py.detach(|| pullback.apply(&seeds))
                        .map_err(|e| output.seed_error(e, &pullback.seed_specs(), &seeds))?,
                )
            }
        }
    }
}
