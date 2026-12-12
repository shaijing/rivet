//! Real matrix functions on Tensor inputs or NumPy arrays.
use super::{is_tensor, tensor_input, tensor_output, to_py_err};
use pyo3::{prelude::*, types::PyTuple};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(matrix_power, m)?)?;
    m.add_function(wrap_pyfunction!(matrix_exp, m)?)?;
    m.add_function(wrap_pyfunction!(qr, m)?)?;
    m.add_function(wrap_pyfunction!(lu, m)?)?;
    m.add_function(wrap_pyfunction!(lstsq, m)?)?;
    m.add_function(wrap_pyfunction!(eigh, m)?)?;
    m.add_function(wrap_pyfunction!(eig, m)?)?;
    m.add_function(wrap_pyfunction!(eigvalsh, m)?)?;
    m.add_function(wrap_pyfunction!(svd, m)?)?;
    m.add_function(wrap_pyfunction!(svdvals, m)?)?;
    m.add_function(wrap_pyfunction!(pinv, m)?)
}

/// Integer matrix power of the last two dimensions. Negative powers use
/// the inverse. Power zero returns an identity with zero derivative.
#[pyfunction]
fn matrix_power(py: Python<'_>, matrix: &Bound<'_, PyAny>, exponent: i64) -> PyResult<Py<PyAny>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let value = py
        .detach(move || a.matrix_power(exponent))
        .map_err(to_py_err)?;
    tensor_output(py, value, native)
}

/// Matrix exponential by scaling and squaring with a diagonal Padé approximant.
#[pyfunction]
fn matrix_exp(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let value = py.detach(move || a.matrix_exp()).map_err(to_py_err)?;
    tensor_output(py, value, native)
}

/// Reduced QR with positive diagonal R. The leading min(m,n) columns
/// must be numerically independent.
#[pyfunction]
fn qr<'py>(py: Python<'py>, matrix: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let (q, r) = py.detach(move || a.qr()).map_err(to_py_err)?;
    PyTuple::new(
        py,
        [tensor_output(py, q, native)?, tensor_output(py, r, native)?],
    )
}

/// Pivoted LU returns P,L,U with A=P@L@U. A zero pivot is an error.
/// Pivot choices are fixed for differentiation, including at ties.
#[pyfunction]
fn lu<'py>(py: Python<'py>, matrix: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let (p, l, u) = py.detach(move || a.lu()).map_err(to_py_err)?;
    PyTuple::new(
        py,
        [
            tensor_output(py, p, native)?,
            tensor_output(py, l, native)?,
            tensor_output(py, u, native)?,
        ],
    )
}

/// Return the minimum-norm least-squares solution. Matrix gradients require full rank.
/// Rank-one right hand sides are vectors, others are matrices.
#[pyfunction]
fn lstsq(py: Python<'_>, matrix: &Bound<'_, PyAny>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let native = is_tensor(matrix) || is_tensor(rhs);
    let (a, b) = (tensor_input(matrix)?, tensor_input(rhs)?);
    let value = py.detach(move || a.lstsq(&b)).map_err(to_py_err)?;
    tensor_output(py, value, native)
}

/// Moore-Penrose inverse. Matrix gradients require full numerical rank.
#[pyfunction]
fn pinv(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let value = py.detach(move || a.pinv()).map_err(to_py_err)?;
    tensor_output(py, value, native)
}

/// Symmetric eigenpairs in ascending order. Reads one triangle and makes
/// the largest-magnitude component of each eigenvector positive. Autograd
/// requires a separated spectrum and a locally stable sign choice.
#[pyfunction]
#[pyo3(signature=(matrix, *, upper=false))]
fn eigh<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
    upper: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let (w, q) = py.detach(move || a.eigh(upper)).map_err(to_py_err)?;
    PyTuple::new(
        py,
        [tensor_output(py, w, native)?, tensor_output(py, q, native)?],
    )
}

/// Ascending eigenvalues of the real symmetric matrix in one triangle.
/// Tracked inputs require distinct eigenvalues.
#[pyfunction]
#[pyo3(signature=(matrix, *, upper=false))]
fn eigvalsh(py: Python<'_>, matrix: &Bound<'_, PyAny>, upper: bool) -> PyResult<Py<PyAny>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let values = py.detach(move || a.eigvalsh(upper)).map_err(to_py_err)?;
    tensor_output(py, values, native)
}

/// Thin U, S, Vh with descending singular values and positive largest
/// components of U columns. Tracked inputs require full numerical rank,
/// distinct singular values and locally stable sign choices.
#[pyfunction]
fn svd<'py>(py: Python<'py>, matrix: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let (u, s, vh) = py.detach(move || a.svd()).map_err(to_py_err)?;
    PyTuple::new(
        py,
        [
            tensor_output(py, u, native)?,
            tensor_output(py, s, native)?,
            tensor_output(py, vh, native)?,
        ],
    )
}

/// Descending singular values. Tracked inputs require a positive, separated spectrum.
#[pyfunction]
fn svdvals(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let values = py.detach(move || a.svdvals()).map_err(to_py_err)?;
    tensor_output(py, values, native)
}

/// Ascending simple real eigenvalues and normalized right eigenvectors.
/// Rejects non-real and repeated spectra or a defective basis. The
/// largest-magnitude component of each column is positive.
#[pyfunction]
fn eig<'py>(py: Python<'py>, matrix: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let native = is_tensor(matrix);
    let a = tensor_input(matrix)?;
    let (w, v) = py.detach(move || a.eig()).map_err(to_py_err)?;
    PyTuple::new(
        py,
        [tensor_output(py, w, native)?, tensor_output(py, v, native)?],
    )
}
