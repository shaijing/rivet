//! PyTree adapters for the Rust abstract interpreter.
mod backend;
mod branch;
mod catalog;
#[cfg(feature = "nvidia-cuda")]
mod cuda;
mod custom;
mod expr;
mod expression;
mod frozen;
mod jet;
mod jit;
pub(crate) mod linear;
mod mapping;
mod operations;
mod partial;
mod registry;
mod residual;
mod types;
use super::tree::Tree;
use crate::tensor::PyTensor;
pub(crate) use expr::PyExpr;
use expr::PyPrimitive;
pub(super) use expr::PyTensorSpec;
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
pub(super) use registry::PyPrimitiveId;
use rivet_core::{
    Tensor,
    autograd::{Expr, Program, TensorSpec, TransformError, try_make_ir},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    expr::register(m)?;
    catalog::register(m)?;
    operations::register(m)?;
    types::register(m)?;
    m.add_class::<backend::Registry>()?;
    expression::register(m)?;
    m.add_class::<frozen::PyFrozenProgram>()?;
    m.add_class::<frozen::PyStatefulProgram>()?;
    m.add_class::<frozen::PyIrLinearization>()?;
    branch::register(m)?;
    #[cfg(feature = "nvidia-cuda")]
    cuda::register(m)?;
    custom::register(m)?;
    registry::register(m)?;
    residual::register(m)?;
    jit::register(m)?;
    jet::register(m)?;
    mapping::register(m)?;
    m.add_class::<partial::PyPartialEvalResult>()?;
    m.add_function(wrap_pyfunction!(partial::partial_eval, m)?)?;
    linear::register(m)?;
    m.add_function(wrap_pyfunction!(_tracing_ir, m)?)?;
    m.add_function(wrap_pyfunction!(_expr_value_and_grad, m)?)?;
    m.add_class::<PyProgramEffect>()?;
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
    fn effects(&self) -> Vec<PyProgramEffect> {
        self.inner
            .effects()
            .into_iter()
            .map(PyProgramEffect)
            .collect()
    }
    #[getter]
    fn instruction_count(&self) -> usize {
        self.inner.operations().len()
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

    #[pyo3(signature=(*,policy=None))]
    fn grad(&self, py: Python<'_>, policy: Option<&residual::PyPolicy>) -> PyResult<Self> {
        let policy = residual::policy(policy);
        Ok(Self {
            inner: py
                .detach(|| self.inner.grad_with_policy(policy))
                .map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.input.copy(py, false),
        })
    }
    #[pyo3(signature=(*,policy=None))]
    fn vjp(&self, py: Python<'_>, policy: Option<&residual::PyPolicy>) -> PyResult<Self> {
        let policy = residual::policy(policy);
        let mut args = self
            .params()
            .iter()
            .map(|t| t.copy(py, true))
            .collect::<Vec<_>>();
        args.push(self.output.copy(py, false));
        Ok(Self {
            inner: py
                .detach(|| self.inner.vjp_with_policy(policy))
                .map_err(failure)?,
            input: Tree::Tuple(args),
            output: self.input.copy(py, false),
        })
    }
    #[pyo3(signature=(*,policy=None))]
    fn jvp(&self, py: Python<'_>, policy: Option<&residual::PyPolicy>) -> PyResult<Self> {
        let policy = residual::policy(policy);
        let args = [true, false]
            .into_iter()
            .flat_map(|keep| self.params().iter().map(move |t| t.copy(py, keep)))
            .collect();
        Ok(Self {
            inner: py
                .detach(|| self.inner.jvp_with_policy(policy))
                .map_err(failure)?,
            input: Tree::Tuple(args),
            output: Tree::Tuple(vec![
                self.output.copy(py, true),
                self.output.copy(py, false),
            ]),
        })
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
    trace_program(py, f, input, &specs)
}
fn trace_program(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    input: Tree,
    specs: &[TensorSpec],
) -> PyResult<PyProgram> {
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
        specs,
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

#[pyfunction]
fn _tracing_ir() -> bool {
    rivet_core::autograd::tracing_ir()
}

#[pyfunction]
fn _expr_value_and_grad(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    params: &Bound<'_, PyAny>,
    has_aux: bool,
) -> PyResult<(PyExpr, Py<PyAny>, Py<PyAny>)> {
    let mut xs = Vec::new();
    let tree = Tree::parse_with(params, &mut xs, &mut Vec::new(), true, &mut |x| {
        if let Ok(x) = x.cast::<PyExpr>() {
            let x = &x.get().inner;
            // An identity instruction isolates aliased formal arguments
            // while retaining the dependency for any enclosing transforms.
            return x.reshape(&x.spec().shape).map(Some).map_err(failure);
        }
        if x.is_instance_of::<PyTensor>() {
            let t = x.cast::<PyTensor>()?;
            return Expr::capture(&t.get().inner).map(Some).map_err(failure);
        }
        Ok(None)
    })?;
    let mut iter = xs.iter();
    let args = tree.map(py, true, &mut || {
        Ok(Py::new(
            py,
            PyExpr {
                inner: iter.next().expect("selected expression").clone(),
            },
        )?
        .into_any())
    })?;
    let primary = f.call1((args,))?;
    let mut aux = py.None();
    let primary = if has_aux {
        let pair = primary.cast_exact::<PyTuple>()?;
        if pair.len() != 2 {
            return Err(PyTypeError::new_err("expected a (loss, aux) pair"));
        }
        let mut diagnostics = Vec::new();
        let info = Tree::parse_with(
            &pair.get_item(1)?,
            &mut diagnostics,
            &mut Vec::new(),
            true,
            &mut |v| {
                if let Ok(t) = v.cast::<PyExpr>() {
                    let expr = t.get().inner.stop_gradient().map_err(failure)?;
                    return Ok(Some(Py::new(py, PyExpr { inner: expr })?.into_any()));
                }
                if let Ok(t) = v.cast::<PyTensor>() {
                    return Ok(Some(
                        Py::new(py, PyTensor::from(t.get().inner.detach()))?.into_any(),
                    ));
                }
                Ok(None)
            },
        )?;
        let mut diagnostics = diagnostics.into_iter();
        aux = info.map(py, true, &mut || {
            Ok(diagnostics.next().expect("auxiliary leaf"))
        })?;
        pair.get_item(0)?
    } else {
        primary
    };
    let loss = if let Ok(t) = primary.cast::<PyExpr>() {
        t.get().inner.clone()
    } else {
        let anchor = xs
            .first()
            .ok_or_else(|| PyValueError::new_err("constant expression needs an input trace"))?;
        anchor
            .constant(&primary.cast::<PyTensor>()?.get().inner)
            .map_err(failure)?
    };
    let mut gradients = loss.grad_wrt(&xs).map_err(failure)?.into_iter();
    let g = tree.map(py, false, &mut || {
        Ok(Py::new(
            py,
            PyExpr {
                inner: gradients.next().expect("gradient per expression"),
            },
        )?
        .into_any())
    })?;
    Ok((PyExpr { inner: loss }, g, aux))
}

#[pyclass(name = "ProgramEffect", module = "rivet.autograd", frozen)]
struct PyProgramEffect(rivet_core::autograd::ProgramEffect);

#[pymethods]
impl PyProgramEffect {
    #[getter]
    fn value_type(&self) -> types::PyValueType {
        types::PyValueType(self.0.value_type())
    }
    #[getter]
    fn path(&self) -> Vec<usize> {
        self.0.path.clone()
    }
    #[getter]
    fn op(&self) -> &'static str {
        self.0.op
    }
    #[getter]
    fn key(&self) -> Option<crate::random::PyRandomKey> {
        self.0.key.map(crate::random::PyRandomKey)
    }
    #[getter]
    fn batch_rank(&self) -> usize {
        self.0.batch_rank
    }
}
