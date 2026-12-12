//! The Python boundary adapts one tensor callback. Rust owns all metrics,
//! seed coloring, sparse recovery and the memory budget check.
use super::{
    callback_error,
    custom::{Owners, Retained},
};
use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::PyValueError,
    prelude::*,
};
use rivet_core::{
    Error, Result, Tensor,
    autograd::{self as ad, CurvatureOperator, FisherMetric, SparseDerivative, SparsityPattern},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCurvatureOperator>()?;
    m.add_class::<PySparsityPattern>()?;
    m.add_class::<PySparseDerivative>()?;
    m.add_function(wrap_pyfunction!(gauss_newton_operator, m)?)?;
    m.add_function(wrap_pyfunction!(gauss_newton_product, m)?)?;
    m.add_function(wrap_pyfunction!(fisher_operator, m)?)?;
    m.add_function(wrap_pyfunction!(fisher_vector_product, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_jacobian, m)?)
}

fn failure(e: Error) -> PyErr {
    match e {
        Error::InvalidArgument { .. } => PyValueError::new_err(e.to_string()),
        _ => to_py_err(e),
    }
}

fn metric(mode: &str) -> PyResult<FisherMetric> {
    match mode {
        "empirical" => Ok(FisherMetric::Empirical),
        "categorical" => Ok(FisherMetric::Categorical),
        _ => Err(PyValueError::new_err(
            "Fisher mode must be 'empirical' or 'categorical'",
        )),
    }
}

fn call(f: &Py<PyAny>, x: &Tensor) -> Result<Tensor> {
    Python::attach(|py| -> PyResult<_> {
        let y = f.call1(py, (PyTensor::from(x.clone()),))?;
        Ok(y.bind(py).cast::<PyTensor>()?.get().inner.clone())
    })
    .map_err(callback_error)
}

#[pyclass(name = "CurvatureOperator", module = "rivet.autograd", frozen)]
struct PyCurvatureOperator(Retained<CurvatureOperator>);

#[pymethods]
impl PyCurvatureOperator {
    fn __traverse__(&self, visit: PyVisit<'_>) -> std::result::Result<(), PyTraverseError> {
        self.0.traverse(&visit)
    }
    fn apply(&self, py: Python<'_>, direction: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.0.apply(&direction.inner))
            .map(PyTensor::from)
            .map_err(failure)
    }
    fn __call__(&self, py: Python<'_>, direction: &PyTensor) -> PyResult<PyTensor> {
        self.apply(py, direction)
    }
}

fn operator(
    py: Python<'_>,
    f: Py<PyAny>,
    x: &PyTensor,
    metric: Option<FisherMetric>,
) -> PyResult<PyCurvatureOperator> {
    let mut owners = Owners::default();
    let op = py
        .detach(|| {
            let eval = |t: &Tensor| owners.capture(std::slice::from_ref(t), || call(&f, t));
            if let Some(metric) = metric {
                ad::fisher_operator(eval, &x.inner, metric)
            } else {
                ad::gauss_newton_operator(eval, &x.inner)
            }
        })
        .map_err(failure)?;
    Ok(PyCurvatureOperator(owners.retain(op)))
}

#[pyfunction]
fn gauss_newton_operator(
    py: Python<'_>,
    f: Py<PyAny>,
    x: &PyTensor,
) -> PyResult<PyCurvatureOperator> {
    operator(py, f, x, None)
}

#[pyfunction]
fn gauss_newton_product(
    py: Python<'_>,
    f: Py<PyAny>,
    x: &PyTensor,
    direction: &PyTensor,
) -> PyResult<PyTensor> {
    py.detach(|| ad::gauss_newton_product(|v| call(&f, v), &x.inner, &direction.inner))
        .map(PyTensor::from)
        .map_err(failure)
}

#[pyfunction(signature=(f,x,*,mode="empirical"))]
fn fisher_operator(
    py: Python<'_>,
    f: Py<PyAny>,
    x: &PyTensor,
    mode: &str,
) -> PyResult<PyCurvatureOperator> {
    operator(py, f, x, Some(metric(mode)?))
}

#[pyfunction(signature=(f,x,direction,*,mode="empirical"))]
fn fisher_vector_product(
    py: Python<'_>,
    f: Py<PyAny>,
    x: &PyTensor,
    direction: &PyTensor,
    mode: &str,
) -> PyResult<PyTensor> {
    let mode = metric(mode)?;
    py.detach(|| ad::fisher_vector_product(|v| call(&f, v), &x.inner, &direction.inner, mode))
        .map(PyTensor::from)
        .map_err(failure)
}

#[pyclass(name = "SparsityPattern", module = "rivet.autograd", frozen)]
struct PySparsityPattern(SparsityPattern);
#[pymethods]
impl PySparsityPattern {
    #[new]
    fn new(rows: usize, cols: usize, row_ptr: Vec<usize>, columns: Vec<usize>) -> PyResult<Self> {
        SparsityPattern::new(rows, cols, row_ptr, columns)
            .map(Self)
            .map_err(failure)
    }
    #[staticmethod]
    fn diagonal(size: usize) -> PyResult<Self> {
        SparsityPattern::diagonal(size).map(Self).map_err(failure)
    }
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.0.shape()
    }
    #[getter]
    fn nnz(&self) -> usize {
        self.0.nnz()
    }
    #[getter]
    fn colors(&self) -> usize {
        self.0.colors()
    }
    #[getter]
    fn row_ptr(&self) -> Vec<usize> {
        self.0.row_ptr().to_vec()
    }
    #[getter]
    fn columns(&self) -> Vec<usize> {
        self.0.columns().to_vec()
    }
}

#[pyclass(name = "SparseDerivative", module = "rivet.autograd", frozen)]
struct PySparseDerivative(SparseDerivative);
#[pymethods]
impl PySparseDerivative {
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.0.shape()
    }
    #[getter]
    fn nnz(&self) -> usize {
        self.0.nnz()
    }
    #[getter]
    fn sweeps(&self) -> usize {
        self.0.sweeps()
    }
    #[getter]
    fn pattern(&self) -> PySparsityPattern {
        PySparsityPattern(self.0.pattern().clone())
    }
    #[getter]
    fn values(&self) -> PyTensor {
        PyTensor::from(self.0.values().clone())
    }
    fn matvec(&self, py: Python<'_>, v: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.0.matvec(&v.inner))
            .map(PyTensor::from)
            .map_err(failure)
    }
    fn transpose_matvec(&self, py: Python<'_>, v: &PyTensor) -> PyResult<PyTensor> {
        py.detach(|| self.0.transpose_matvec(&v.inner))
            .map(PyTensor::from)
            .map_err(failure)
    }
    #[pyo3(signature=(*,max_bytes=1<<30))]
    fn to_dense(&self, py: Python<'_>, max_bytes: usize) -> PyResult<PyTensor> {
        py.detach(|| self.0.to_dense(max_bytes))
            .map(PyTensor::from)
            .map_err(failure)
    }
}

#[pyfunction(signature=(f,x,*,pattern=None,verify=true))]
fn sparse_jacobian(
    py: Python<'_>,
    f: Py<PyAny>,
    x: &PyTensor,
    pattern: Option<&PySparsityPattern>,
    verify: bool,
) -> PyResult<PySparseDerivative> {
    py.detach(|| ad::sparse_jacobian(|v| call(&f, v), &x.inner, pattern.map(|p| &p.0), verify))
        .map(PySparseDerivative)
        .map_err(failure)
}

#[pyfunction(signature=(f,x,*,pattern=None,verify=true))]
fn sparse_hessian(
    py: Python<'_>,
    f: Py<PyAny>,
    x: &PyTensor,
    pattern: Option<&PySparsityPattern>,
    verify: bool,
) -> PyResult<PySparseDerivative> {
    py.detach(|| ad::sparse_hessian(|v| call(&f, v), &x.inner, pattern.map(|p| &p.0), verify))
        .map(PySparseDerivative)
        .map_err(failure)
}
