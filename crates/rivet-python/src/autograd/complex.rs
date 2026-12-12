use crate::{complex::PyComplexTensor as C, error::to_py_err, tensor::PyTensor};
use pyo3::prelude::*;
use rivet_core::{ComplexTensor, Result, autograd as ad};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Push>()?;
    m.add_class::<Pull>()?;
    m.add_function(wrap_pyfunction!(complex_linearize, m)?)?;
    m.add_function(wrap_pyfunction!(complex_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(complex_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(_complex_value_and_grad, m)?)?;
    m.add_function(wrap_pyfunction!(_holomorphic_grad, m)?)
}
fn callback(f: &Py<PyAny>, x: &ComplexTensor) -> Result<ComplexTensor> {
    Python::attach(|py| -> PyResult<_> {
        let out = f.call1(py, (C::from(x.clone()),))?;
        Ok(out.bind(py).cast::<C>()?.get().inner.clone())
    })
    .map_err(super::callback_error)
}
#[pyclass(name = "ComplexLinearization", module = "rivet.autograd", frozen)]
struct Push(super::Handle<ad::ComplexLinearization>);
#[pymethods]
impl Push {
    fn apply(&self, py: Python<'_>, direction: &C) -> PyResult<C> {
        let l = self.0.get(false)?;
        py.detach(|| l.apply(&direction.inner))
            .map(C::from)
            .map_err(to_py_err)
    }
    fn __call__(&self, py: Python<'_>, direction: &C) -> PyResult<C> {
        self.apply(py, direction)
    }
    fn transpose(&self, py: Python<'_>, seed: &C) -> PyResult<C> {
        let l = self.0.get(false)?;
        py.detach(|| l.transpose(&seed.inner))
            .map(C::from)
            .map_err(to_py_err)
    }
    fn apply_once(&self, py: Python<'_>, direction: &C) -> PyResult<C> {
        let l = self.0.get(true)?;
        py.detach(|| l.apply(&direction.inner))
            .map(C::from)
            .map_err(to_py_err)
    }
}
#[pyclass(name = "ComplexPullback", module = "rivet.autograd", frozen)]
struct Pull(super::Handle<ad::ComplexPullback>);
#[pymethods]
impl Pull {
    fn apply(&self, py: Python<'_>, seed: &C) -> PyResult<C> {
        let l = self.0.get(false)?;
        py.detach(|| l.apply(&seed.inner))
            .map(C::from)
            .map_err(to_py_err)
    }
    fn __call__(&self, py: Python<'_>, seed: &C) -> PyResult<C> {
        self.apply(py, seed)
    }
    fn apply_once(&self, py: Python<'_>, seed: &C) -> PyResult<C> {
        let l = self.0.get(true)?;
        py.detach(|| l.apply(&seed.inner))
            .map(C::from)
            .map_err(to_py_err)
    }
}
#[pyfunction]
fn complex_linearize(py: Python<'_>, f: Py<PyAny>, x: &C) -> PyResult<(C, Push)> {
    let (y, l) = py
        .detach(|| ad::complex_linearize(|v| callback(&f, v), &x.inner))
        .map_err(to_py_err)?;
    Ok((y.into(), Push(super::Handle::new(l))))
}
#[pyfunction]
fn complex_vjp(py: Python<'_>, f: Py<PyAny>, x: &C) -> PyResult<(C, Pull)> {
    let (y, l) = py
        .detach(|| ad::complex_vjp(|v| callback(&f, v), &x.inner))
        .map_err(to_py_err)?;
    Ok((y.into(), Pull(super::Handle::new(l))))
}
#[pyfunction]
fn complex_jvp(py: Python<'_>, f: Py<PyAny>, x: &C, direction: &C) -> PyResult<(C, C)> {
    let (y, dy) = py
        .detach(|| ad::complex_jvp(|v| callback(&f, v), &x.inner, &direction.inner))
        .map_err(to_py_err)?;
    Ok((y.into(), dy.into()))
}
#[pyfunction]
fn _complex_value_and_grad(py: Python<'_>, f: Py<PyAny>, x: &C) -> PyResult<(PyTensor, C)> {
    let objective = |v: &ComplexTensor| {
        Python::attach(|py| -> PyResult<_> {
            let out = f.call1(py, (C::from(v.clone()),))?;
            Ok(out.bind(py).cast::<PyTensor>()?.get().inner.clone())
        })
        .map_err(super::callback_error)
    };
    let (y, dx) = py
        .detach(|| ad::complex_value_and_grad(objective)(&x.inner))
        .map_err(to_py_err)?;
    Ok((y.into(), dx.into()))
}
#[pyfunction]
fn _holomorphic_grad(py: Python<'_>, f: Py<PyAny>, x: &C) -> PyResult<C> {
    py.detach(|| ad::holomorphic_grad(|v| callback(&f, v))(&x.inner))
        .map(C::from)
        .map_err(to_py_err)
}
