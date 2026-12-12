//! Trace the logical lane once and replay the whole-array rewrite into
//! the caller's trace, or run it directly on concrete tensor arguments.
use super::{PyExpr, PyProgram, PyTensor, TensorSpec, Tree, failure, trace_program};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyInt, PyList, PyTuple},
};
use rivet_core::autograd::tracing_ir;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ProgramVmap>()
}

// Parse once, retaining neither Python axis containers nor Python callbacks.
// A single integer or None is a tree prefix, including for a custom node.
enum Axes {
    Axis(Option<isize>),
    Sequence(Vec<Self>),
    Dict(Vec<(String, Self)>),
}

impl Axes {
    fn parse(value: &Bound<'_, PyAny>, depth: usize) -> PyResult<Self> {
        if depth > 64 {
            return Err(PyValueError::new_err(
                "vmap axis trees must be acyclic and at most 64 levels deep",
            ));
        }
        if value.is_none() {
            return Ok(Self::Axis(None));
        }
        if value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>() {
            let axes = value
                .try_iter()?
                .map(|v| Self::parse(&v?, depth + 1))
                .collect::<PyResult<_>>()?;
            return Ok(Self::Sequence(axes));
        }
        if let Ok(dict) = value.cast::<PyDict>() {
            let fields = dict
                .iter()
                .map(|(k, v)| Ok((k.extract::<String>()?, Self::parse(&v, depth + 1)?)))
                .collect::<PyResult<_>>()?;
            return Ok(Self::Dict(fields));
        }
        let axis = value
            .cast_exact::<PyInt>()
            .map_err(|_| PyTypeError::new_err("vmap axes must be integer or None"))?;
        Ok(Self::Axis(Some(axis.extract()?)))
    }

    fn expand(&self, tree: &Tree, output: bool, axes: &mut Vec<Option<isize>>) -> PyResult<()> {
        let mismatch = || {
            PyValueError::new_err(if output {
                "out_axes must match the output tree"
            } else {
                "in_axes must match the positional arguments"
            })
        };
        if let Self::Axis(axis) = self {
            if output || axis.is_none() {
                axes.resize(axes.len() + tree.leaf_count(), *axis);
                return Ok(());
            }
            match tree {
                Tree::Tensor => axes.push(*axis),
                Tree::Static(_) => {
                    return Err(PyTypeError::new_err(
                        "static vmap arguments require in_axes=None",
                    ));
                }
                Tree::Tuple(items) | Tree::List(items) => {
                    for item in items {
                        self.expand(item, output, axes)?;
                    }
                }
                Tree::Custom(node) => {
                    for item in &node.children {
                        self.expand(item, output, axes)?;
                    }
                }
                Tree::Dict { items, .. } => {
                    for (_, item) in items {
                        self.expand(item, output, axes)?;
                    }
                }
            }
            return Ok(());
        }
        match (self, tree) {
            (
                Self::Sequence(children),
                Tree::Tuple(items)
                | Tree::List(items)
                | Tree::Custom(rivet_core::autograd::PyTreeNode {
                    children: items, ..
                }),
            ) if children.len() == items.len() => {
                for (axis, item) in children.iter().zip(items) {
                    axis.expand(item, output, axes)?;
                }
            }
            (Self::Dict(fields), Tree::Dict { items, .. }) if fields.len() == items.len() => {
                for (key, item) in items {
                    let (_, axis) = fields.iter().find(|(k, _)| k == key).ok_or_else(mismatch)?;
                    axis.expand(item, output, axes)?;
                }
            }
            _ => return Err(mismatch()),
        }
        Ok(())
    }

    fn outputs(&self, tree: &Tree) -> PyResult<Vec<Option<isize>>> {
        // A matching tree prefix takes priority over the flat convention.
        // For ("tag", (x, y)), (None, 0) maps both x and y at axis 0.
        let mut axes = Vec::new();
        let Err(mismatch) = self.expand(tree, true, &mut axes) else {
            return Ok(axes);
        };
        // Eager vmap also accepts one entry per tensor leaf.
        if let Self::Sequence(items) = self
            && items.len() == tree.leaf_count()
            && let Some(axes) = items
                .iter()
                .map(|axis| match axis {
                    Self::Axis(v) => Some(*v),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
        {
            return Ok(axes);
        }
        Err(mismatch)
    }
}

fn spec(value: &Bound<'_, PyAny>) -> PyResult<TensorSpec> {
    if let Ok(expr) = value.cast::<PyExpr>() {
        Ok(expr.get().inner.spec().clone())
    } else {
        Ok(TensorSpec::of(&value.cast::<PyTensor>()?.get().inner))
    }
}

fn parse(value: &Bound<'_, PyAny>, specs: &mut Vec<TensorSpec>) -> PyResult<Tree> {
    Tree::parse_with(value, specs, &mut Vec::new(), true, &mut |x| {
        if x.is_instance_of::<PyExpr>() || x.is_instance_of::<PyTensor>() {
            spec(x).map(Some)
        } else {
            Ok(None)
        }
    })
}

fn lane_specs(specs: &mut [TensorSpec], axes: &[Option<isize>]) -> PyResult<usize> {
    let mut batch = None;
    for (spec, &axis) in specs.iter_mut().zip(axes) {
        let Some(axis) = axis else {
            continue;
        };
        let rank = spec.shape.rank();
        let dim = if axis < 0 {
            rank.checked_sub(axis.unsigned_abs())
        } else {
            ((axis as usize) < rank).then_some(axis as usize)
        }
        .ok_or_else(|| failure(rivet_core::Error::InvalidAxis { axis, rank }))?;
        let mut dims = spec.shape.dims().to_vec();
        let size = dims.remove(dim);
        if batch.replace(size).is_some_and(|b| b != size) {
            return Err(PyValueError::new_err(
                "all mapped dimensions must have the same length",
            ));
        }
        *spec = TensorSpec::new(dims, spec.dtype, spec.device.clone()).map_err(failure)?;
    }
    batch.ok_or_else(|| PyValueError::new_err("expected at least one mapped input"))
}

#[pyclass(name = "_ProgramVmap", module = "rivet._rivet", frozen)]
struct ProgramVmap {
    input: Axes,
    output: Axes,
    force: bool,
}

#[pymethods]
impl ProgramVmap {
    #[new]
    fn new(
        in_axes: &Bound<'_, PyAny>,
        out_axes: &Bound<'_, PyAny>,
        randomness: &str,
        strategy: &str,
    ) -> PyResult<Self> {
        if !matches!(randomness, "error" | "same" | "different" | "split") {
            return Err(PyValueError::new_err(
                "vmap randomness must be 'error', 'same', 'different' or 'split'",
            ));
        }
        let force = match strategy {
            "program" => true,
            "auto" => false,
            _ => {
                return Err(PyValueError::new_err(
                    "vmap strategy must be 'auto' or 'program'",
                ));
            }
        };
        Ok(Self {
            input: Axes::parse(in_axes, 0)?,
            output: Axes::parse(out_axes, 0)?,
            force,
        })
    }

    fn apply<'py>(
        &self,
        py: Python<'py>,
        f: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: &Bound<'py, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let program = f.cast::<PyProgram>().ok().map(|p| p.get());
        // Dispatch before invoking f. A failing trace is never retried in
        // eager mode and therefore cannot duplicate user side effects.
        if program.is_none() && !self.force && !tracing_ir() {
            return Ok(py.NotImplemented());
        }
        let mut specs = Vec::new();
        let signature = if let Some(p) = program {
            p.input.arguments(args.as_any(), &mut specs, spec)?;
            &p.input
        } else {
            &parse(args.as_any(), &mut specs)?
        };
        let mut axes = Vec::new();
        self.input.expand(signature, false, &mut axes)?;
        let size = lane_specs(&mut specs, &axes)?;
        let mut actual = args.clone();
        let traced;
        let lane = if let Some(p) = program {
            p
        } else {
            let mut input = signature.copy(py, true);
            if !kwargs.is_empty() {
                // The Python adapter unpacks the final parameter as keywords.
                // Tensor keywords are dynamic shared inputs, not constants.
                let Tree::Tuple(items) = &mut input else {
                    unreachable!("positional arguments")
                };
                items.push(parse(kwargs.as_any(), &mut specs)?);
                axes.resize(specs.len(), None);
                actual = PyTuple::new(
                    py,
                    args.iter()
                        .chain(std::iter::once(kwargs.clone().into_any()))
                        .collect::<Vec<_>>(),
                )?;
            }
            traced = trace_program(py, f, input, &specs)?;
            &traced
        };
        let outputs = self.output.outputs(&lane.output)?;
        let batched = py
            .detach(|| lane.inner.vmap(size, &axes, &outputs))
            .map_err(failure)?;
        lane.with_program(py, batched).__call__(py, &actual)
    }
}
