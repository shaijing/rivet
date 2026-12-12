//! Python container handling for functional VJPs. Only a Rust tree descriptor
//! survives the callback, never its callable or mutable output containers.
use crate::{error::to_py_err as core_error, tensor::PyTensor};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList, PyString, PyTuple},
};
use rivet_core::{
    Tensor,
    autograd::{MultiPullback, Pullback, TransformError, try_vjp_many},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPullback>()?;
    m.add_function(wrap_pyfunction!(vjp, m)?)
}

enum Tree {
    Tensor,
    Tuple(Vec<Self>),
    List(Vec<Self>),
    Dict(Vec<(String, Self)>),
}

impl Tree {
    fn extract(
        value: &Bound<'_, PyAny>,
        leaves: &mut Vec<Tensor>,
        parents: &mut Vec<*mut pyo3::ffi::PyObject>,
    ) -> PyResult<Self> {
        if let Ok(t) = value.cast::<PyTensor>() {
            leaves.push(t.get().inner.clone());
            return Ok(Self::Tensor);
        }
        // A shared subtree may appear more than once. Only ancestors can
        // make a cycle. Bound nesting consistently with auxiliary outputs.
        if parents.len() >= 64 || parents.contains(&value.as_ptr()) {
            return Err(PyValueError::new_err(
                "vjp output must be acyclic and nested at most 64 containers deep",
            ));
        }
        parents.push(value.as_ptr());
        let tree = if let Ok(items) = value.cast_exact::<PyTuple>() {
            Self::Tuple(
                items
                    .iter()
                    .map(|v| Self::extract(&v, leaves, parents))
                    .collect::<PyResult<_>>()?,
            )
        } else if let Ok(items) = value.cast_exact::<PyList>() {
            Self::List(
                items
                    .iter()
                    .map(|v| Self::extract(&v, leaves, parents))
                    .collect::<PyResult<_>>()?,
            )
        } else if let Ok(items) = value.cast_exact::<PyDict>() {
            Self::Dict(
                items
                    .iter()
                    .map(|(k, v)| {
                        let key = k.cast_exact::<PyString>().map_err(|_| {
                            PyTypeError::new_err("vjp output dictionary keys must be strings")
                        })?;
                        Ok((
                            key.to_str()?.to_owned(),
                            Self::extract(&v, leaves, parents)?,
                        ))
                    })
                    .collect::<PyResult<_>>()?,
            )
        } else {
            return Err(PyTypeError::new_err(
                "vjp output must contain only Tensor leaves in tuple, list or dict containers",
            ));
        };
        parents.pop();
        Ok(tree)
    }

    fn rebuild(
        &self,
        py: Python<'_>,
        values: &mut std::vec::IntoIter<Tensor>,
    ) -> PyResult<Py<PyAny>> {
        match self {
            Self::Tensor => wrap(py, values.next().expect("one value per tensor leaf")),
            Self::Tuple(items) | Self::List(items) => {
                let children = items
                    .iter()
                    .map(|item| item.rebuild(py, values))
                    .collect::<PyResult<Vec<_>>>()?;
                if matches!(self, Self::Tuple(_)) {
                    Ok(PyTuple::new(py, children)?.into_any().unbind())
                } else {
                    Ok(PyList::new(py, children)?.into_any().unbind())
                }
            }
            Self::Dict(items) => {
                let result = PyDict::new(py);
                for (key, node) in items {
                    result.set_item(key, node.rebuild(py, values)?)?;
                }
                Ok(result.into_any().unbind())
            }
        }
    }

    fn seeds(&self, seed: &Bound<'_, PyAny>, leaves: &mut Vec<Tensor>) -> PyResult<()> {
        match self {
            Self::Tensor => leaves.push(seed.cast::<PyTensor>()?.get().inner.clone()),
            Self::Tuple(items) => {
                Self::sequence_seeds(items, seed.cast_exact::<PyTuple>()?.iter(), leaves)?;
            }
            Self::List(items) => {
                Self::sequence_seeds(items, seed.cast_exact::<PyList>()?.iter(), leaves)?;
            }
            Self::Dict(items) => {
                let dict = seed.cast_exact::<PyDict>()?;
                if items.len() != dict.len() {
                    return Err(PyValueError::new_err(
                        "vjp seed keys must match the output dictionary",
                    ));
                }
                // Resolve by key so different insertion orders are equivalent.
                for (key, item) in items {
                    let child = dict.get_item(key)?.ok_or_else(|| {
                        PyValueError::new_err(format!("vjp seed missing output key {key:?}"))
                    })?;
                    item.seeds(&child, leaves)?;
                }
            }
        }
        Ok(())
    }

    fn sequence_seeds<'py>(
        items: &[Self],
        values: impl ExactSizeIterator<Item = Bound<'py, PyAny>>,
        leaves: &mut Vec<Tensor>,
    ) -> PyResult<()> {
        if values.len() != items.len() {
            return Err(PyValueError::new_err(format!(
                "vjp seed expected {} entries, got {}",
                items.len(),
                values.len()
            )));
        }
        for (item, value) in items.iter().zip(values) {
            item.seeds(&value, leaves)?;
        }
        Ok(())
    }
}

fn wrap(py: Python<'_>, value: Tensor) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyTensor::from(value))?.into_any())
}

fn gradients(py: Python<'_>, mut grads: Vec<Tensor>) -> PyResult<Py<PyAny>> {
    if grads.len() == 1 {
        return wrap(py, grads.pop().expect("one gradient"));
    }
    Ok(PyTuple::new(py, grads.into_iter().map(PyTensor::from))?
        .into_any()
        .unbind())
}

enum Inner {
    Single(Pullback),
    Many {
        pullback: MultiPullback,
        output: Tree,
        count: usize,
    },
}

/// A reusable vector-Jacobian product with a fixed output structure.
#[pyclass(name = "Pullback", module = "rivet.autograd", frozen)]
struct PyPullback(Inner);

#[pymethods]
impl PyPullback {
    /// Match each output tensor with a seed of the same shape, dtype and device.
    fn __call__(&self, py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match &self.0 {
            Inner::Single(pb) => {
                let seed = seed.cast::<PyTensor>()?.get();
                wrap(py, py.detach(|| pb.apply(&seed.inner)).map_err(core_error)?)
            }
            Inner::Many {
                pullback,
                output,
                count,
            } => {
                let mut seeds = Vec::with_capacity(*count);
                output.seeds(seed, &mut seeds)?;
                gradients(
                    py,
                    py.detach(|| pullback.apply(&seeds)).map_err(core_error)?,
                )
            }
        }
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
        match &self.0 {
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
                output,
                count,
            } => {
                let mut flat = Vec::with_capacity(*count);
                output.seeds(seeds, &mut flat)?;
                gradients(
                    py,
                    py.detach(|| pullback.apply_batched(&flat, chunk_size))
                        .map_err(core_error)?,
                )
            }
        }
    }

    /// Apply seed one to a single rank-zero Tensor output.
    fn apply_scalar(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.0 {
            Inner::Single(pb) => wrap(py, py.detach(|| pb.apply_scalar()).map_err(core_error)?),
            Inner::Many {
                pullback,
                output: Tree::Tensor,
                ..
            } => gradients(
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
/// One input returns a Tensor gradient. Multiple inputs return a tuple.
#[pyfunction(signature=(f,x,*args))]
fn vjp(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    x: &PyTensor,
    args: &Bound<'_, PyTuple>,
) -> PyResult<(Py<PyAny>, PyPullback)> {
    let mut many;
    let inputs = if args.is_empty() {
        std::slice::from_ref(&x.inner)
    } else {
        many = Vec::with_capacity(1 + args.len());
        many.push(x.inner.clone());
        for arg in args {
            many.push(arg.cast::<PyTensor>()?.get().inner.clone());
        }
        &many
    };
    let mut output = Tree::Tensor;
    let (values, pullback) = try_vjp_many(
        |xs| -> PyResult<_> {
            let result = if let [t] = xs {
                f.call1((PyTensor::from(t.clone()),))?
            } else {
                f.call1(PyTuple::new(py, xs.iter().cloned().map(PyTensor::from))?)?
            };
            let mut leaves = Vec::new();
            output = Tree::extract(&result, &mut leaves, &mut Vec::new())?;
            if leaves.is_empty() {
                return Err(PyValueError::new_err(
                    "vjp output requires at least one Tensor leaf",
                ));
            }
            Ok(leaves)
        },
        inputs,
    )
    .map_err(|e| match e {
        TransformError::Core(e) => core_error(e),
        TransformError::Callback(e) => e,
    })?;
    let count = values.len();
    let result = output.rebuild(py, &mut values.into_iter())?;
    let inner = if inputs.len() == 1 && matches!(output, Tree::Tensor) {
        Inner::Single(pullback.into_single().map_err(core_error)?)
    } else {
        Inner::Many {
            pullback,
            output,
            count,
        }
    };
    Ok((result, PyPullback(inner)))
}
