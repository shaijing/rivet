//! CPU dense linear systems. Preserve the module's Tensor/NumPy return convention.
use super::{is_tensor, tensor_input, tensor_output, to_py_err};
use pyo3::prelude::*;
use rivet_core::Tensor;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_solve, m)?)?;
    m.add_function(wrap_pyfunction!(inverse, m)?)?;
    m.add_function(wrap_pyfunction!(det, m)?)?;
    m.add_function(wrap_pyfunction!(slogdet, m)?)
}

/// Solve AX=B with broadcast batch axes. Select vector=True for stacked
/// vectors, or omit it to treat only a rank-one RHS as a vector.
#[pyfunction(signature=(matrix,rhs,*,transpose=false,vector=None))]
fn solve(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    transpose: bool,
    vector: Option<bool>,
) -> PyResult<Py<PyAny>> {
    let native = is_tensor(matrix) || is_tensor(rhs);
    let (a, b) = (tensor_input(matrix)?, tensor_input(rhs)?);
    let y = py
        .detach(move || a.solve_with_options(&b, transpose, vector.unwrap_or(b.rank() == 1)))
        .map_err(to_py_err)?;
    tensor_output(py, y, native)
}

fn unary(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    op: fn(&Tensor) -> rivet_core::Result<Tensor>,
) -> PyResult<Py<PyAny>> {
    let a = tensor_input(matrix)?;
    let y = py.detach(move || op(&a)).map_err(to_py_err)?;
    tensor_output(py, y, is_tensor(matrix))
}

/// Compute the inverse of each square matrix by solving against the identity.
#[pyfunction]
fn inverse(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    unary(py, matrix, Tensor::inverse)
}

/// Compute determinants over the last two axes.
#[pyfunction]
fn det(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    unary(py, matrix, Tensor::det)
}

/// Return the discrete determinant sign and the logarithm of its absolute value.
#[pyfunction]
fn slogdet(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let a = tensor_input(matrix)?;
    let (s, y) = py.detach(move || a.slogdet()).map_err(to_py_err)?;
    let native = is_tensor(matrix);
    Ok((tensor_output(py, s, native)?, tensor_output(py, y, native)?))
}

/// Solve a single CSR system for an [n] or [n,k] right-hand side.
/// Values and rhs are CPU float32 or float64. Zero-based integer columns
/// may repeat within a row. Transpose solves A.T @ x = rhs. Partial pivoting
/// uses float64 without regularization. Fill-in can require quadratic space.
#[pyfunction(signature=(values,columns,row_ptr,rhs,*,transpose=false))]
fn sparse_solve(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    columns: &Bound<'_, PyAny>,
    row_ptr: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    transpose: bool,
) -> PyResult<Py<PyAny>> {
    let native = [values, columns, row_ptr, rhs].into_iter().any(is_tensor);
    let values = tensor_input(values)?;
    let columns = tensor_input(columns)?;
    let row_ptr = tensor_input(row_ptr)?;
    let rhs = tensor_input(rhs)?;
    let out = py
        .detach(move || values.sparse_solve(&columns, &row_ptr, &rhs, transpose))
        .map_err(to_py_err)?;
    tensor_output(py, out, native)
}
