use pyo3::{exceptions::PyValueError, prelude::*};

use rivet_core::{MatrixSide, TriangularOptions};

use crate::{
    error::to_py_err,
    tensor::{is_tensor, tensor_input, tensor_matmul, tensor_output},
};

/// Return the linked OpenBLAS threading model and configured thread count.
#[pyfunction]
fn openblas_info() -> (&'static str, usize) {
    rivet_core::openblas_info()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(openblas_info, module)?)?;
    module.add_function(wrap_pyfunction!(solve, module)?)?;
    module.add_function(wrap_pyfunction!(inv, module)?)?;
    module.add_function(wrap_pyfunction!(det, module)?)?;
    module.add_function(wrap_pyfunction!(cholesky, module)?)?;
    module.add_function(wrap_pyfunction!(lu, module)?)?;
    module.add_function(wrap_pyfunction!(qr, module)?)?;
    module.add_function(wrap_pyfunction!(svd, module)?)?;
    module.add_function(wrap_pyfunction!(eigh, module)?)?;
    module.add_function(wrap_pyfunction!(addmm, module)?)?;
    module.add_function(wrap_pyfunction!(addmv, module)?)?;
    module.add_function(wrap_pyfunction!(addr, module)?)?;
    module.add_function(wrap_pyfunction!(argmax_abs, module)?)?;
    module.add_function(wrap_pyfunction!(batch_addmv, module)?)?;
    module.add_function(wrap_pyfunction!(batch_mv, module)?)?;
    module.add_function(wrap_pyfunction!(batch_triangular_solve, module)?)?;
    module.add_function(wrap_pyfunction!(batch_triangular_solve_vector, module)?)?;
    module.add_function(wrap_pyfunction!(batched_addmm, module)?)?;
    module.add_function(wrap_pyfunction!(givens_rotation, module)?)?;
    module.add_function(wrap_pyfunction!(gram, module)?)?;
    module.add_function(wrap_pyfunction!(gram_update, module)?)?;
    module.add_function(wrap_pyfunction!(matmul, module)?)?;
    module.add_function(wrap_pyfunction!(matrix_copy, module)?)?;
    module.add_function(wrap_pyfunction!(symmetric_matmul, module)?)?;
    module.add_function(wrap_pyfunction!(symmetric_mv, module)?)?;
    module.add_function(wrap_pyfunction!(symmetric_rank1_update, module)?)?;
    module.add_function(wrap_pyfunction!(symmetric_rank2_update, module)?)?;
    module.add_function(wrap_pyfunction!(symmetric_rank2k_update, module)?)?;
    module.add_function(wrap_pyfunction!(triangular_matmul, module)?)?;
    module.add_function(wrap_pyfunction!(triangular_mv, module)?)?;
    module.add_function(wrap_pyfunction!(triangular_solve, module)?)?;
    module.add_function(wrap_pyfunction!(dot, module)?)?;
    module.add_function(wrap_pyfunction!(mv, module)?)?;
    module.add_function(wrap_pyfunction!(norm, module)?)?;
    module.add_function(wrap_pyfunction!(norm_l1, module)?)?;
    module.add_function(wrap_pyfunction!(outer, module)?)?;
    Ok(())
}

fn matrix_side(side: &str) -> PyResult<MatrixSide> {
    match side {
        "left" => Ok(MatrixSide::Left),
        "right" => Ok(MatrixSide::Right),
        _ => Err(PyValueError::new_err("side must be left or right")),
    }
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
    let side = matrix_side(side)?;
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

// Convert all inputs before releasing the GIL. Mixed inputs return a Tensor.
macro_rules! linear_op {
    ($(#[$meta:meta])* $name:ident($($input:ident),+ $(; $($key:ident : $ty:ty = $default:literal),+)? $(| $side:ident)?) => $call:expr) => {
        $(#[$meta])*
        #[pyfunction]
        #[pyo3(signature = ($($input),+ $(, *, $($key = $default),+)? $(, $side = "left")?))]
        #[allow(clippy::too_many_arguments)]
        fn $name(
            py: Python<'_>,
            $($input: &Bound<'_, PyAny>),+
            $(, $($key: $ty),+)?
            $(, $side: &str)?
        ) -> PyResult<Py<PyAny>> {
            $(let $side = matrix_side($side)?;)?
            let native = false $(|| is_tensor($input))+;
            $(let $input = tensor_input($input)?;)+
            let output = py.detach(move || $call).map_err(to_py_err)?;
            tensor_output(py, output, native)
        }
    };
}

linear_op!(
    /// Compute a vector dot product.
    dot(lhs, rhs) => lhs.dot(&rhs));

linear_op!(
    /// Multiply a matrix by a vector.
    mv(matrix, vector) => matrix.mv(&vector));

linear_op!(
    /// Return the L2 norm of all elements.
    norm(x) => x.norm());

linear_op!(
    /// Return the sum of absolute values.
    norm_l1(x) => x.norm_l1());

linear_op!(
    /// Compute the outer product of two vectors.
    outer(x, y) => x.outer(&y));

linear_op!(
    /// Compute beta*add + alpha*(matrix @ vector).
    addmv(add, matrix, vector; alpha: f64 = 1.0, beta: f64 = 1.0)
    => add.addmv(&matrix, &vector, alpha, beta));

linear_op!(
    /// Compute beta*add + alpha*outer(x, y).
    addr(add, x, y; alpha: f64 = 1.0, beta: f64 = 1.0)
    => add.addr(&x, &y, alpha, beta));

linear_op!(
    /// Multiply matrices by vectors, broadcasting batch dimensions.
    batch_mv(matrix, vector; transpose: bool = false)
    => matrix.batch_mv(&vector, transpose));

linear_op!(
    /// Add scaled, broadcast matrix-vector products to beta*add.
    batch_addmv(add, matrix, vector; alpha: f64 = 1.0, beta: f64 = 1.0, transpose: bool = false)
    => add.batch_addmv(&matrix, &vector, alpha, beta, transpose));

linear_op!(
    /// Compute A @ A.T, or A.T @ A with transpose=True.
    gram(matrix; transpose: bool = false)
    => matrix.gram(transpose));

linear_op!(
    /// Add a scaled Gram matrix to beta*add using one triangle of add.
    gram_update(add, matrix; transpose: bool = false, alpha: f64 = 1.0, beta: f64 = 1.0, upper: bool = false)
    => add.gram_update(&matrix, transpose, alpha, beta, upper));

linear_op!(
    /// Add alpha*outer(x, x) to beta*add using one triangle of add.
    symmetric_rank1_update(add, x; alpha: f64 = 1.0, beta: f64 = 1.0, upper: bool = false)
    => add.symmetric_rank1_update(&x, alpha, beta, upper));

linear_op!(
    /// Add alpha*(outer(x, y) + outer(y, x)) to the symmetric beta*add.
    symmetric_rank2_update(add, x, y; alpha: f64 = 1.0, beta: f64 = 1.0, upper: bool = false)
    => add.symmetric_rank2_update(&x, &y, alpha, beta, upper));

linear_op!(
    /// Add alpha*(a @ b.T + b @ a.T) to the symmetric beta*add, optionally transposing both inputs.
    symmetric_rank2k_update(add, a, b; transpose: bool = false, alpha: f64 = 1.0, beta: f64 = 1.0, upper: bool = false)
    => add.symmetric_rank2k_update(&a, &b, transpose, alpha, beta, upper));

linear_op!(
    /// Multiply a symmetric matrix by a vector using only the selected triangle.
    symmetric_mv(matrix, rhs; upper: bool = false)
    => matrix.symmetric_mv(&rhs, upper));

linear_op!(
    /// Multiply a triangular matrix by a vector, optionally ignoring diagonal values.
    triangular_mv(matrix, rhs; upper: bool = false, unit_diagonal: bool = false)
    => matrix.triangular_mv(&rhs, upper, unit_diagonal));

linear_op!(
    /// Return a scaled, optionally transposed copy of a matrix.
    matrix_copy(matrix; transpose: bool = false, alpha: f64 = 1.0)
    => matrix.matrix_copy(transpose, alpha));

linear_op!(
    /// Multiply by a symmetric matrix on the selected side.
    symmetric_matmul(matrix, rhs; upper: bool = false | side)
    => matrix.symmetric_matmul_with_side(&rhs, upper, side));

linear_op!(
    /// Multiply by a triangular matrix on the selected side.
    triangular_matmul(matrix, rhs; upper: bool = false, unit_diagonal: bool = false, transpose: bool = false | side)
    => matrix.triangular_matmul_with_options(&rhs, TriangularOptions { upper, unit_diagonal, transpose, side }));

linear_op!(
    /// Solve triangular systems with matrix right-hand sides and broadcast batch axes.
    batch_triangular_solve(matrix, rhs; upper: bool = false, unit_diagonal: bool = false, transpose: bool = false | side)
    => matrix.batch_triangular_solve(&rhs, TriangularOptions { upper, unit_diagonal, transpose, side }));

linear_op!(
    /// Solve triangular systems with vector right-hand sides and broadcast batch axes.
    batch_triangular_solve_vector(matrix, rhs; upper: bool = false, unit_diagonal: bool = false, transpose: bool = false | side)
    => matrix.batch_triangular_solve_vector(&rhs, TriangularOptions { upper, unit_diagonal, transpose, side }));

/// Return the logical flat index of the first largest absolute value.
#[pyfunction]
fn argmax_abs(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<usize> {
    let x = tensor_input(x)?;
    py.detach(move || x.argmax_abs()).map_err(to_py_err)
}

/// Return (cosine, sine, radius), or None for nonfinite arguments.
#[pyfunction]
fn givens_rotation(a: f64, b: f64) -> Option<(f64, f64, f64)> {
    rivet_core::givens_rotation(a, b)
}

linear_op!(
    /// Solve A X = B with a vector or matrix right-hand side.
    solve(a,b) => a.solve(&b));
linear_op!(
    /// Invert a real square matrix.
    inv(a) => a.inv());
linear_op!(
    /// Compute the determinant as a zero-dimensional array or tensor.
    det(a) => a.det());
linear_op!(
    /// Return the lower Cholesky factor, using the lower triangle of A.
    cholesky(a) => a.cholesky());

macro_rules! decomposition {
    ($(#[$doc:meta])* $name:ident, $($value:ident),+) => {
        $(#[$doc])*
        #[pyfunction]
        fn $name(py: Python<'_>, a: &Bound<'_,PyAny>) -> PyResult<Py<PyAny>> {
            let native=is_tensor(a);
            let a=tensor_input(a)?;
            let ($($value,)+)=py.detach(move || a.$name()).map_err(to_py_err)?;
            Ok(pyo3::types::PyTuple::new(py, [$(tensor_output(py,$value,native)?),+])?.unbind().into_any())
        }
    };
}
decomposition!(
    /// Partial pivoting LU with A = P @ L @ U.
    lu,
    p,
    l,
    u
);
decomposition!(
    /// Reduced QR factorization (Q, R).
    qr,
    q,
    r
);
decomposition!(
    /// Reduced SVD (U, S, Vt) with descending singular values.
    svd,
    u,
    s,
    vt
);
decomposition!(
    /// Ascending eigenvalues and column eigenvectors using the lower triangle.
    eigh,
    w,
    v
);
