use pyo3::{exceptions::PyValueError, prelude::*};
use rivet_core::{MatrixSide, TriangularOptions};

use crate::{
    error::to_py_err,
    tensor::{is_tensor, tensor_input, tensor_matmul, tensor_output},
};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(matmul, module)?)?;
    module.add_function(wrap_pyfunction!(addmm, module)?)?;
    module.add_function(wrap_pyfunction!(batched_addmm, module)?)?;
    module.add_function(wrap_pyfunction!(triangular_solve, module)?)
}

/// Multiply matrices, broadcasting leading dimensions if requested.
#[pyfunction]
#[pyo3(signature = (lhs, rhs, *, broadcast=true))]
fn matmul(
    py: Python<'_>,
    lhs: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    broadcast: bool,
) -> PyResult<Py<PyAny>> {
    let native = is_tensor(lhs) || is_tensor(rhs);
    let (lhs, rhs) = (tensor_input(lhs)?, tensor_input(rhs)?);
    let out = py
        .detach(move || tensor_matmul(&lhs, &rhs, broadcast))
        .map_err(to_py_err)?;
    tensor_output(py, out, native)
}

/// Compute beta*add + alpha*(lhs @ rhs) for rank-two inputs.
#[pyfunction]
#[pyo3(signature = (add, lhs, rhs, *, alpha=1.0, beta=1.0))]
fn addmm(
    py: Python<'_>,
    add: &Bound<'_, PyAny>,
    lhs: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    alpha: f64,
    beta: f64,
) -> PyResult<Py<PyAny>> {
    let native = is_tensor(add) || is_tensor(lhs) || is_tensor(rhs);
    let (add, lhs, rhs) = (tensor_input(add)?, tensor_input(lhs)?, tensor_input(rhs)?);
    let out = py
        .detach(move || add.addmm(&lhs, &rhs, alpha, beta))
        .map_err(to_py_err)?;
    tensor_output(py, out, native)
}

/// Fused batched matrix multiplication. Use reduce=True to sum batch products.
#[pyfunction]
#[pyo3(signature = (add, lhs, rhs, *, alpha=1.0, beta=1.0, reduce=false))]
fn batched_addmm(
    py: Python<'_>,
    add: &Bound<'_, PyAny>,
    lhs: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> PyResult<Py<PyAny>> {
    let native = is_tensor(add) || is_tensor(lhs) || is_tensor(rhs);
    let (add, lhs, rhs) = (tensor_input(add)?, tensor_input(lhs)?, tensor_input(rhs)?);
    let out = py
        .detach(move || {
            if reduce {
                add.addbmm(&lhs, &rhs, alpha, beta)
            } else {
                add.baddbmm(&lhs, &rhs, alpha, beta)
            }
        })
        .map_err(to_py_err)?;
    tensor_output(py, out, native)
}

/// Solve a triangular system for matrix or explicit vector right-hand sides.
#[pyfunction]
#[pyo3(signature = (matrix, rhs, *, upper=false, unit_diagonal=false, transpose=false, side="left", vector=false))]
#[allow(clippy::too_many_arguments)]
fn triangular_solve(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    rhs: &Bound<'_, PyAny>,
    upper: bool,
    unit_diagonal: bool,
    transpose: bool,
    side: &str,
    vector: bool,
) -> PyResult<Py<PyAny>> {
    let side = match side {
        "left" => MatrixSide::Left,
        "right" => MatrixSide::Right,
        _ => return Err(PyValueError::new_err("side must be left or right")),
    };
    let native = is_tensor(matrix) || is_tensor(rhs);
    let (matrix, rhs) = (tensor_input(matrix)?, tensor_input(rhs)?);
    let options = TriangularOptions {
        upper,
        unit_diagonal,
        transpose,
        side,
    };
    let out = py
        .detach(move || {
            if vector {
                matrix.batch_triangular_solve_vector(&rhs, options)
            } else if matrix.rank() > 2 || rhs.rank() > 2 {
                matrix.batch_triangular_solve(&rhs, options)
            } else {
                matrix.triangular_solve_with_options(&rhs, options)
            }
        })
        .map_err(to_py_err)?;
    tensor_output(py, out, native)
}
