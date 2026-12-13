//! A symbolic selector owns a program for each possible branch. A concrete
//! selector runs only its chosen callback, in the caller's active AD scope.
use super::{Expr, Program, PyExpr, PyTensor, TensorSpec, Tree, failure, trace_program};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyInt, PyTuple},
};
use rivet_core::autograd::branch_index;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cond, m)?)?;
    m.add_function(wrap_pyfunction!(switch, m)?)
}

fn concrete_index(value: &Bound<'_, PyAny>, count: usize, conditional: bool) -> PyResult<usize> {
    if let Ok(t) = value.cast::<PyTensor>() {
        return branch_index(&t.get().inner, count, conditional).map_err(failure);
    }
    let index = value.cast::<PyInt>()?;
    if conditional {
        return Ok(usize::from(!index.is_truthy()?));
    }
    // Compare before conversion so unbounded Python integers also clip.
    if index.lt(0)? {
        Ok(0)
    } else if index.ge(count)? {
        Ok(count - 1)
    } else {
        index.extract()
    }
}

fn operand(anchor: &Expr, value: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(expr) = value.cast::<PyExpr>() {
        Ok(expr.get().inner.clone())
    } else {
        anchor
            .constant(&value.cast::<PyTensor>()?.get().inner)
            .map_err(failure)
    }
}

fn trace(f: &Bound<'_, PyAny>, specs: &[TensorSpec]) -> PyResult<Program> {
    let inputs = Tree::Tuple(specs.iter().map(|_| Tree::Tensor).collect());
    let branch = trace_program(f.py(), f, inputs, specs)?;
    if !matches!(branch.output, Tree::Tensor) {
        return Err(PyTypeError::new_err(
            "a branch must return a single Tensor or Expr",
        ));
    }
    Ok(branch.inner)
}

fn choose<'py>(
    selector: &Bound<'py, PyAny>,
    branches: &[Bound<'py, PyAny>],
    operands: &Bound<'py, PyTuple>,
    conditional: bool,
) -> PyResult<Py<PyAny>> {
    let py = selector.py();
    if operands.is_empty() {
        return Err(PyValueError::new_err(
            "expected at least one branch operand",
        ));
    }
    if branches.is_empty() {
        return Err(PyValueError::new_err("switch needs at least one branch"));
    }
    if !branches.iter().all(|b| b.is_callable()) {
        return Err(PyTypeError::new_err("branches must be callable"));
    }
    if let Ok(symbol) = selector.cast::<PyExpr>() {
        let selector = &symbol.get().inner;
        if selector.spec().shape.rank() != 0 {
            return Err(PyValueError::new_err("branch selector must be a scalar"));
        }
        let xs = operands
            .iter()
            .map(|x| operand(selector, &x))
            .collect::<PyResult<Vec<_>>>()?;
        let specs = xs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
        let programs = branches
            .iter()
            .map(|f| trace(f, &specs))
            .collect::<PyResult<Vec<_>>>()?;
        let inner = if conditional {
            selector.cond(&programs[0], &programs[1], &xs)
        } else {
            selector.switch(&programs, &xs)
        }
        .map_err(failure)?;
        return Ok(Py::new(py, PyExpr { inner })?.into_any());
    }

    let i = concrete_index(selector, branches.len(), conditional)?;
    // A static selector inside make_ir is resolved without tracing dead code.
    let mut anchor = None;
    for arg in operands.iter() {
        if let Ok(symbol) = arg.cast::<PyExpr>() {
            anchor = Some(symbol.get().inner.clone());
        } else {
            arg.cast::<PyTensor>()?;
        }
    }
    let value = branches[i].call1(operands)?;
    if let Some(anchor) = anchor {
        Ok(Py::new(
            py,
            PyExpr {
                inner: operand(&anchor, &value)?,
            },
        )?
        .into_any())
    } else {
        value.cast::<PyTensor>()?;
        Ok(value.unbind())
    }
}

/// Evaluate true_fun for a nonzero predicate, false_fun otherwise.
#[pyfunction(signature=(pred,true_fun,false_fun,*operands))]
fn cond<'py>(
    pred: &Bound<'py, PyAny>,
    true_fun: &Bound<'py, PyAny>,
    false_fun: &Bound<'py, PyAny>,
    operands: &Bound<'py, PyTuple>,
) -> PyResult<Py<PyAny>> {
    choose(pred, &[true_fun.clone(), false_fun.clone()], operands, true)
}

/// Call the branch at index, clipping to the first and last branch.
#[pyfunction(signature=(index,branches,*operands))]
fn switch<'py>(
    index: &Bound<'py, PyAny>,
    branches: Vec<Bound<'py, PyAny>>,
    operands: &Bound<'py, PyTuple>,
) -> PyResult<Py<PyAny>> {
    choose(index, &branches, operands, false)
}

fn bound(anchor: &Expr, x: &Bound<'_, PyAny>, integer: bool) -> PyResult<Expr> {
    if let Ok(expr) = x.cast::<PyExpr>() {
        let value = &expr.get().inner;
        if integer && value.spec().dtype != rivet_core::DType::I64 {
            return value.to_dtype(rivet_core::DType::I64).map_err(failure);
        }
        return Ok(value.clone());
    }
    let dtype = if integer {
        rivet_core::DType::I64
    } else {
        anchor.spec().dtype
    };
    if let Ok(t) = x.cast::<PyTensor>() {
        let t = &t.get().inner;
        if t.rank() != 0 || !t.dtype().is_int() {
            return Err(PyValueError::new_err("expected a scalar integer bound"));
        }
        return anchor
            .constant(&t.to_dtype(dtype).map_err(failure)?)
            .map_err(failure);
    }
    let n = x.cast_exact::<PyInt>()?.extract::<i64>()?;
    if integer {
        anchor.integer(n, dtype).map_err(failure)
    } else {
        anchor.scalar(n as f64).map_err(failure)
    }
}

#[pymethods]
impl PyExpr {
    #[pyo3(signature=(cond_fun,body_fun,max_steps))]
    fn _while_loop(
        &self,
        cond_fun: &Bound<'_, PyAny>,
        body_fun: &Bound<'_, PyAny>,
        max_steps: Option<usize>,
    ) -> PyResult<Self> {
        let sig = std::slice::from_ref(self.inner.spec());
        let cond = trace(cond_fun, sig)?;
        let body = trace(body_fun, sig)?;
        let inner = self
            .inner
            .while_loop(&cond, &body, max_steps)
            .map_err(failure)?;
        Ok(Self { inner })
    }
    fn _fori_loop(
        &self,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
        body_fun: &Bound<'_, PyAny>,
        max_steps: usize,
    ) -> PyResult<Self> {
        let integer = [lower, upper].iter().all(|v| {
            v.cast::<PyExpr>()
                .map_or(true, |x| x.get().inner.spec().dtype.is_int())
        });
        let lower = bound(&self.inner, lower, integer)?;
        let upper = bound(&self.inner, upper, integer)?;
        let body = trace(body_fun, &[lower.spec().clone(), self.inner.spec().clone()])?;
        let inner = self
            .inner
            .dynamic_fori_loop(&lower, &upper, &body, max_steps)
            .map_err(failure)?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyExpr {
    fn _checkpoint(&self, f: &Bound<'_, PyAny>) -> PyResult<Self> {
        let p = trace(f, std::slice::from_ref(self.inner.spec()))?;
        Ok(Self {
            inner: self.inner.checkpoint(&p).map_err(failure)?,
        })
    }
}
