//! PyTree adapters for the Rust abstract interpreter.
mod expr;
use super::tree::Tree;
use crate::tensor::PyTensor;
pub(crate) use expr::PyExpr;
use expr::{PyPrimitive, PyTensorSpec};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rivet_core::{
    Tensor,
    autograd::{Expr, Program, TensorSpec, TransformError, try_make_ir},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    expr::register(m)?;
    m.add_class::<PyProgram>()?;
    m.add_function(wrap_pyfunction!(make_ir, m)?)?;
    m.add_function(wrap_pyfunction!(eval_shape, m)?)
}

fn failure(e: rivet_core::Error) -> PyErr {
    match e {
        rivet_core::Error::Autograd(_) => crate::error::to_py_err(e),
        _ => PyValueError::new_err(e.to_string()),
    }
}

#[derive(FromPyObject)]
enum Axes {
    One(Option<isize>),
    Many(Vec<Option<isize>>),
}
impl Axes {
    fn as_slice(&self) -> &[Option<isize>] {
        match self {
            Self::One(x) => std::slice::from_ref(x),
            Self::Many(xs) => xs,
        }
    }
}

enum Argument {
    Array(Tensor),
    Symbol(Expr),
}
fn argument(x: &Bound<'_, PyAny>) -> PyResult<Argument> {
    if let Ok(e) = x.cast::<PyExpr>() {
        Ok(Argument::Symbol(e.get().inner.clone()))
    } else {
        Ok(Argument::Array(x.cast::<PyTensor>()?.get().inner.clone()))
    }
}

#[pyclass(name = "Program", module = "rivet.autograd", frozen)]
pub(crate) struct PyProgram {
    inner: Program,
    input: Tree,
    output: Tree,
}

fn specs(py: Python<'_>, tree: &Tree, values: &[TensorSpec]) -> PyResult<Py<PyAny>> {
    let mut specs = values.iter();
    tree.map(py, true, &mut || {
        Ok(Py::new(
            py,
            PyTensorSpec {
                inner: specs.next().expect("spec per leaf").clone(),
            },
        )?
        .into_any())
    })
}

impl PyProgram {
    fn with_program(&self, py: Python<'_>, inner: Program) -> Self {
        Self {
            inner,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        }
    }
    fn params(&self) -> &[Tree] {
        let Tree::Tuple(items) = &self.input else {
            unreachable!("positional input tree")
        };
        items
    }
}

#[pymethods]
impl PyProgram {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }
    #[getter]
    fn input_specs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        specs(py, &self.input, self.inner.inputs())
    }
    #[getter]
    fn output_specs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        specs(py, &self.output, &self.inner.output_specs())
    }
    #[getter]
    fn residuals(&self) -> Vec<(usize, PyTensor)> {
        self.inner
            .residuals()
            .map(|(i, t)| (i, PyTensor::from(t.clone())))
            .collect()
    }
    #[getter]
    fn instruction_count(&self) -> usize {
        self.inner.instructions().len()
    }
    #[getter]
    fn instructions(&self) -> Vec<(PyPrimitive, Vec<usize>, PyTensorSpec)> {
        self.inner
            .instructions()
            .iter()
            .map(|s| {
                (
                    PyPrimitive {
                        inner: s.op.clone(),
                    },
                    s.args.clone(),
                    PyTensorSpec {
                        inner: s.spec.clone(),
                    },
                )
            })
            .collect()
    }
    #[getter]
    fn outputs(&self) -> Vec<usize> {
        self.inner.outputs().to_vec()
    }
    fn __repr__(&self) -> String {
        format!(
            "Program(inputs={}, instructions={}, outputs={})",
            self.inner.inputs().len(),
            self.instruction_count(),
            self.inner.outputs().len()
        )
    }
    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut xs = Vec::new();
        self.input.arguments(args.as_any(), &mut xs, argument)?;
        if let Some(anchor) = xs.iter().find_map(|v| match v {
            Argument::Symbol(e) => Some(e),
            _ => None,
        }) {
            let inputs = xs
                .iter()
                .map(|v| match v {
                    Argument::Symbol(e) => Ok(e.clone()),
                    Argument::Array(t) => anchor.constant(t),
                })
                .collect::<rivet_core::Result<Vec<_>>>()
                .map_err(failure)?;
            let mut out = self.inner.replay(&inputs).map_err(failure)?.into_iter();
            self.output.map(py, true, &mut || {
                Ok(Py::new(
                    py,
                    PyExpr {
                        inner: out.next().expect("expression per leaf"),
                    },
                )?
                .into_any())
            })
        } else {
            let inputs = xs
                .into_iter()
                .map(|v| match v {
                    Argument::Array(t) => t,
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>();
            let ys = py.detach(|| self.inner.run(&inputs)).map_err(failure)?;
            self.output.rebuild(py, &mut ys.into_iter())
        }
    }

    fn grad(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            inner: py.detach(|| self.inner.grad()).map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.input.copy(py, false),
        })
    }
    fn vjp(&self, py: Python<'_>) -> PyResult<Self> {
        let mut args = self
            .params()
            .iter()
            .map(|t| t.copy(py, true))
            .collect::<Vec<_>>();
        args.push(self.output.copy(py, false));
        Ok(Self {
            inner: py.detach(|| self.inner.vjp()).map_err(failure)?,
            input: Tree::Tuple(args),
            output: self.input.copy(py, false),
        })
    }
    fn jvp(&self, py: Python<'_>) -> PyResult<Self> {
        let args = [true, false]
            .into_iter()
            .flat_map(|keep| self.params().iter().map(move |t| t.copy(py, keep)))
            .collect();
        Ok(Self {
            inner: py.detach(|| self.inner.jvp()).map_err(failure)?,
            input: Tree::Tuple(args),
            output: Tree::Tuple(vec![
                self.output.copy(py, true),
                self.output.copy(py, false),
            ]),
        })
    }
    #[pyo3(signature=(size,in_axes=Axes::One(Some(0)),out_axes=Axes::One(Some(0))))]
    fn vmap(&self, py: Python<'_>, size: usize, in_axes: Axes, out_axes: Axes) -> PyResult<Self> {
        let inner = py
            .detach(|| {
                self.inner
                    .vmap(size, in_axes.as_slice(), out_axes.as_slice())
            })
            .map_err(failure)?;
        Ok(self.with_program(py, inner))
    }
    fn optimized(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(self.with_program(py, py.detach(|| self.inner.optimized()).map_err(failure)?))
    }
    fn pruned(&self, py: Python<'_>) -> Self {
        self.with_program(py, self.inner.pruned())
    }

    #[pyo3(signature=(*known))]
    fn specialize(&self, py: Python<'_>, known: &Bound<'_, PyTuple>) -> PyResult<Self> {
        if known.len() != self.params().len() {
            return Err(PyValueError::new_err("expected one argument per parameter"));
        }
        let mut fixed = Vec::new();
        let mut dynamic = Vec::new();
        for (t, v) in self.params().iter().zip(known) {
            if v.is_none() {
                fixed.resize(fixed.len() + t.leaf_count(), None);
                dynamic.push(t.copy(py, true));
            } else {
                t.arguments(&v, &mut fixed, |x| {
                    Ok(Some(x.cast::<PyTensor>()?.get().inner.clone()))
                })?;
            }
        }
        let inner = py
            .detach(|| self.inner.specialize(&fixed))
            .map_err(failure)?;
        Ok(Self {
            inner,
            input: Tree::Tuple(dynamic),
            output: self.output.copy(py, true),
        })
    }
}

#[pyfunction(signature=(f,*inputs))]
fn make_ir(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    inputs: &Bound<'_, PyTuple>,
) -> PyResult<PyProgram> {
    let mut specs = Vec::new();
    let input = Tree::parse_with(
        inputs.as_any(),
        &mut specs,
        &mut Vec::new(),
        true,
        &mut |x| {
            if let Ok(s) = x.cast::<PyTensorSpec>() {
                return Ok(Some(s.get().inner.clone()));
            }
            Ok(x.cast::<PyTensor>()
                .ok()
                .map(|t| TensorSpec::of(&t.get().inner)))
        },
    )?;
    let mut output = None;
    let inner = try_make_ir(
        |xs| -> PyResult<_> {
            let mut args = xs.iter();
            let params = input.map(py, true, &mut || {
                Ok(Py::new(
                    py,
                    PyExpr {
                        inner: args.next().expect("one argument per leaf").clone(),
                    },
                )?
                .into_any())
            })?;
            let y = f.call1(params.bind(py).cast::<PyTuple>()?)?;
            let mut values = Vec::new();
            output = Some(Tree::parse_with(
                &y,
                &mut values,
                &mut Vec::new(),
                true,
                &mut |x| {
                    if let Ok(e) = x.cast::<PyExpr>() {
                        return Ok(Some(e.get().inner.clone()));
                    }
                    if let Ok(t) = x.cast::<PyTensor>() {
                        return xs[0].constant(&t.get().inner).map(Some).map_err(failure);
                    }
                    if x.is_instance_of::<PyTensorSpec>() {
                        return Err(PyTypeError::new_err(
                            "expected an expression, got a shape specification",
                        ));
                    }
                    Ok(None)
                },
            )?);
            Ok(values)
        },
        &specs,
    )
    .map_err(|e| match e {
        TransformError::Callback(e) => e,
        TransformError::Core(e) => failure(e),
    })?;
    Ok(PyProgram {
        inner,
        input,
        output: output.expect("successful trace"),
    })
}

#[pyfunction(signature=(f,*inputs))]
fn eval_shape(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    inputs: &Bound<'_, PyTuple>,
) -> PyResult<Py<PyAny>> {
    make_ir(py, f, inputs)?.output_specs(py)
}
