//! Parse Python arguments and preserve callback exceptions. Axis traversal,
//! random policies and differentiable output stacking live in rivet-core.
use super::tree::Tree;
use crate::error::to_py_err as core_error;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyInt, PyList, PyTuple},
};
use rivet_core::{
    Error, Tensor,
    autograd::{TransformError, VmapOptions, VmapRandomness, try_vmap},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVmap>()
}

enum Axes {
    One(Option<isize>),
    Sequence(Vec<Axes>),
    Mapping(Vec<(String, Axes)>),
}

fn axis(value: &Bound<'_, PyAny>) -> PyResult<isize> {
    value
        .cast_exact::<PyInt>()
        .map_err(|_| PyTypeError::new_err("vmap axes must be integers"))?
        .extract()
}

impl Axes {
    fn parse(value: &Bound<'_, PyAny>, depth: usize) -> PyResult<Self> {
        if depth > 64 {
            return Err(PyValueError::new_err(
                "in_axes must be acyclic and at most 64 levels deep",
            ));
        }
        if value.is_none() {
            return Ok(Self::One(None));
        }
        if value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>() {
            return Ok(Self::Sequence(
                value
                    .try_iter()?
                    .map(|v| Self::parse(&v?, depth + 1))
                    .collect::<PyResult<_>>()?,
            ));
        }
        if let Ok(dict) = value.cast::<PyDict>() {
            return Ok(Self::Mapping(
                dict.iter()
                    .map(|(k, v)| Ok((k.extract::<String>()?, Self::parse(&v, depth + 1)?)))
                    .collect::<PyResult<_>>()?,
            ));
        }
        Ok(Self::One(Some(axis(value)?)))
    }

    fn expand(&self, tree: &Tree, out: &mut Vec<Option<isize>>) -> PyResult<()> {
        let mismatch =
            || PyValueError::new_err("in_axes must match the positional argument structure");
        match (self, tree) {
            (Self::One(d), Tree::Tensor) => out.push(*d),
            (Self::One(None), Tree::Static(_)) => (),
            (Self::One(_), Tree::Static(_)) => {
                return Err(PyTypeError::new_err(
                    "non-Tensor vmap inputs need in_axes=None",
                ));
            }
            (Self::One(_), Tree::List(items) | Tree::Tuple(items)) => {
                for child in items {
                    self.expand(child, out)?;
                }
            }
            (Self::One(_), Tree::Custom(node)) => {
                for child in &node.children {
                    self.expand(child, out)?;
                }
            }
            (Self::Sequence(axes), Tree::Custom(node)) if axes.len() == node.children.len() => {
                for (axis, child) in axes.iter().zip(&node.children) {
                    axis.expand(child, out)?;
                }
            }
            (Self::One(_), Tree::Dict { items, .. }) => {
                for (_, child) in items {
                    self.expand(child, out)?;
                }
            }
            (Self::Sequence(axes), Tree::List(items) | Tree::Tuple(items))
                if axes.len() == items.len() =>
            {
                for (d, child) in axes.iter().zip(items) {
                    d.expand(child, out)?;
                }
            }
            (Self::Mapping(axes), Tree::Dict { items, .. }) if axes.len() == items.len() => {
                for (key, child) in items {
                    let (_, d) = axes.iter().find(|(k, _)| k == key).ok_or_else(mismatch)?;
                    d.expand(child, out)?;
                }
            }
            _ => return Err(mismatch()),
        }
        Ok(())
    }
}

#[pyclass(name = "_Vmap", module = "rivet._rivet", frozen)]
struct PyVmap {
    input: Axes,
    output: Vec<isize>,
    randomness: VmapRandomness,
}

#[pymethods]
impl PyVmap {
    #[new]
    fn new(
        in_axes: &Bound<'_, PyAny>,
        out_axes: &Bound<'_, PyAny>,
        randomness: &str,
    ) -> PyResult<Self> {
        let input = Axes::parse(in_axes, 0)?;
        let output = if out_axes.is_instance_of::<PyTuple>() || out_axes.is_instance_of::<PyList>()
        {
            out_axes
                .try_iter()?
                .map(|v| axis(&v?))
                .collect::<PyResult<_>>()?
        } else {
            vec![axis(out_axes)?]
        };
        let randomness = match randomness {
            "error" => VmapRandomness::Error,
            "same" => VmapRandomness::Same,
            "different" | "split" => VmapRandomness::Different,
            _ => {
                return Err(PyValueError::new_err(
                    "vmap randomness must be 'error', 'same', 'different' or 'split'",
                ));
            }
        };
        Ok(Self {
            input,
            output,
            randomness,
        })
    }

    fn apply(
        &self,
        py: Python<'_>,
        f: Py<PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Py<PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let mut inputs = Vec::new();
        // A whole positional argument with axis None can pass through
        // unchanged, including opaque objects such as a Generator.
        let template = if let Axes::Sequence(axes) = &self.input {
            if axes.len() != args.len() {
                return Err(PyValueError::new_err(
                    "in_axes must match the number of positional arguments",
                ));
            }
            let items = args
                .iter()
                .zip(axes)
                .map(|(arg, axes)| match axes {
                    Axes::One(None) => Ok(Tree::Static(arg.unbind())),
                    _ => Tree::primal(&arg, &mut inputs),
                })
                .collect::<PyResult<_>>()?;
            Tree::Tuple(items)
        } else {
            Tree::primal(args.as_any(), &mut inputs)?
        };
        let mut in_axes = Vec::with_capacity(inputs.len());
        self.input.expand(&template, &mut in_axes)?;
        let options = VmapOptions {
            in_axes,
            out_axes: self.output.clone(),
            randomness: self.randomness,
        };
        let mut result_tree: Option<Tree> = None;
        let values = py
            .detach(|| {
                try_vmap(
                    |lane| {
                        Python::attach(|py| -> PyResult<Vec<Tensor>> {
                            let args = template.rebuild(py, &mut lane.iter().cloned())?;
                            let value = f
                                .bind(py)
                                .call(args.bind(py).cast::<PyTuple>()?, Some(kwargs.bind(py)))?;
                            let mut leaves = Vec::new();
                            if let Some(schema) = &result_tree {
                                schema.seeds(&value, &mut leaves)?;
                            } else {
                                // Gradients of structured parameters use None
                                // for static positions. Validate those in the
                                // prototype just as in subsequent lanes.
                                let schema = Tree::primal(&value, &mut leaves)?;
                                if !matches!(schema, Tree::Tensor) {
                                    leaves.clear();
                                    schema.seeds(&value, &mut leaves)?;
                                }
                                result_tree = Some(schema);
                            }
                            Ok(leaves)
                        })
                    },
                    &inputs,
                    &options,
                )
            })
            .map_err(|err| match err {
                TransformError::Callback(err) => err,
                TransformError::Core(
                    err @ (Error::InvalidArgument { .. }
                    | Error::InvalidAxis { .. }
                    | Error::ShapeMismatchBinary { .. }),
                ) => PyValueError::new_err(err.to_string()),
                TransformError::Core(err) => core_error(err),
            })?;
        result_tree
            .expect("one callback even on empty batches")
            .rebuild(py, &mut values.into_iter())
    }
}
