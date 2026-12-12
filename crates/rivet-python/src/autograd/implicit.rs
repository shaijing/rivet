//! Adapt Tensor callbacks to Rust's matrix-free implicit solve boundary.
use super::callback_error;
use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{prelude::*, types::PyTuple};
use rivet_core::{
    Result, Tensor,
    autograd::{self, ImplicitOperator, SolveOptions},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyImplicitOperator>()?;
    m.add_function(wrap_pyfunction!(custom_linear_solve, m)?)?;
    m.add_function(wrap_pyfunction!(custom_root, m)?)
}

#[pyclass(name = "ImplicitOperator", module = "rivet.autograd", frozen)]
struct PyImplicitOperator(ImplicitOperator);

#[pymethods]
impl PyImplicitOperator {
    fn __call__(&self, py: Python<'_>, x: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.0.apply(&x.inner))
            .map(PyTensor::from)
            .map_err(to_py_err)
    }
}

fn equation(f: Py<PyAny>) -> impl Fn(&Tensor, &[Tensor]) -> Result<Tensor> {
    move |x, params| {
        Python::attach(|py| -> PyResult<_> {
            let mut args = Vec::with_capacity(1 + params.len());
            args.push(PyTensor::from(x.clone()));
            args.extend(params.iter().cloned().map(PyTensor::from));
            let value = f.bind(py).call1(PyTuple::new(py, args)?)?;
            Ok(value.cast::<PyTensor>()?.get().inner.clone())
        })
        .map_err(callback_error)
    }
}

fn solver(f: Py<PyAny>) -> impl Fn(&ImplicitOperator, &Tensor) -> Result<Tensor> {
    move |op, b| {
        Python::attach(|py| -> PyResult<_> {
            let value = f
                .bind(py)
                .call1((PyImplicitOperator(op.clone()), PyTensor::from(b.clone())))?;
            Ok(value.cast::<PyTensor>()?.get().inner.clone())
        })
        .map_err(callback_error)
    }
}

fn parameters(values: Vec<Py<PyTensor>>) -> Vec<Tensor> {
    values.into_iter().map(|x| x.get().inner.clone()).collect()
}

/// Solve matvec(x, *params) = b. Both solvers receive (operator, rhs).
/// The transpose solver receives the actual transposed operator. Only the
/// equation is differentiated. The implicit derivative supports first order.
#[pyfunction]
#[pyo3(signature=(matvec, b, solve, transpose_solve, *, params=Vec::new(), rtol=1e-5, atol=1e-7))]
#[allow(clippy::too_many_arguments)]
fn custom_linear_solve(
    py: Python<'_>,
    matvec: Py<PyAny>,
    b: &PyTensor,
    solve: Py<PyAny>,
    transpose_solve: Py<PyAny>,
    params: Vec<Py<PyTensor>>,
    rtol: f64,
    atol: f64,
) -> PyResult<PyTensor> {
    let params = parameters(params);
    py.detach(move || {
        autograd::custom_linear_solve(
            equation(matvec),
            &b.inner,
            &params,
            solver(solve),
            solver(transpose_solve),
            SolveOptions { rtol, atol },
        )
    })
    .map(PyTensor::from)
    .map_err(to_py_err)
}

/// Solve f(x, *params) = 0. The guess and numerical iteration are not
/// differentiated. Tangent and transpose solvers receive (operator, rhs).
/// The implicit derivative assumes a nonsingular root Jacobian.
#[pyfunction]
#[pyo3(signature=(f, initial_guess, solve, tangent_solve, transpose_solve, *, params=Vec::new(), rtol=1e-5, atol=1e-7))]
#[allow(clippy::too_many_arguments)]
fn custom_root(
    py: Python<'_>,
    f: Py<PyAny>,
    initial_guess: &PyTensor,
    solve: Py<PyAny>,
    tangent_solve: Py<PyAny>,
    transpose_solve: Py<PyAny>,
    params: Vec<Py<PyTensor>>,
    rtol: f64,
    atol: f64,
) -> PyResult<PyTensor> {
    let params = parameters(params);
    py.detach(move || {
        autograd::custom_root(
            equation(f),
            &initial_guess.inner,
            &params,
            solver(solve),
            solver(tangent_solve),
            solver(transpose_solve),
            SolveOptions { rtol, atol },
        )
    })
    .map(PyTensor::from)
    .map_err(to_py_err)
}
