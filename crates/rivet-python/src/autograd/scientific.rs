//! The Rust integrator owns all adaptive decisions and the replay schedule.
use super::callback_error;
use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rivet_core::{
    Error,
    autograd::{self as ad, OdeOptions, OdeStrategy, SolveOptions},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOdeSolution>()?;
    m.add_function(wrap_pyfunction!(ode_solve, m)?)?;
    m.add_function(wrap_pyfunction!(implicit_ridge, m)?)
}

fn failure(e: Error) -> PyErr {
    match e {
        Error::InvalidArgument { .. } => PyValueError::new_err(e.to_string()),
        _ => to_py_err(e),
    }
}

#[pyclass(name = "OdeSolution", module = "rivet.autograd", frozen)]
struct PyOdeSolution(ad::OdeSolution);
#[pymethods]
impl PyOdeSolution {
    #[getter]
    fn value(&self) -> PyTensor {
        PyTensor::from(self.0.value.clone())
    }
    #[getter]
    fn accepted_steps(&self) -> usize {
        self.0.accepted_steps
    }
    #[getter]
    fn rejected_steps(&self) -> usize {
        self.0.rejected_steps
    }
    #[getter]
    fn evaluations(&self) -> usize {
        self.0.evaluations
    }
    #[getter]
    fn checkpoints(&self) -> usize {
        self.0.checkpoints
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction(signature=(rhs,initial,t0,t1,*,params=Vec::new(),strategy="unroll",initial_steps=8,max_steps=4096,checkpoint_interval=8,rtol=1e-6,atol=1e-8))]
fn ode_solve(
    py: Python<'_>,
    rhs: Py<PyAny>,
    initial: &PyTensor,
    t0: f64,
    t1: f64,
    params: Vec<Py<PyTensor>>,
    strategy: &str,
    initial_steps: usize,
    max_steps: usize,
    checkpoint_interval: usize,
    rtol: f64,
    atol: f64,
) -> PyResult<PyOdeSolution> {
    if !rhs.bind(py).is_callable() {
        return Err(PyTypeError::new_err(
            "expected a callable ODE right-hand side",
        ));
    }
    let strategy = match strategy {
        "unroll" => OdeStrategy::Unroll,
        "adjoint" => OdeStrategy::Adjoint,
        _ => {
            return Err(PyValueError::new_err(
                "expected strategy 'unroll' or 'adjoint'",
            ));
        }
    };
    let options = OdeOptions {
        strategy,
        initial_steps,
        max_steps,
        checkpoint_interval,
        rtol,
        atol,
    };
    let params = params
        .iter()
        .map(|p| p.get().inner.clone())
        .collect::<Vec<_>>();
    py.detach(move || {
        ad::ode_solve(
            move |t, y, p| {
                Python::attach(|py| -> PyResult<_> {
                    let mut args = Vec::<Py<PyAny>>::with_capacity(p.len() + 2);
                    args.push(t.into_pyobject(py)?.unbind().into_any());
                    for v in std::iter::once(y).chain(p) {
                        args.push(Py::new(py, PyTensor::from(v.clone()))?.into_any());
                    }
                    let out = rhs.call1(py, PyTuple::new(py, args)?)?;
                    Ok(out.bind(py).cast::<PyTensor>()?.get().inner.clone())
                })
                .map_err(callback_error)
            },
            &initial.inner,
            t0,
            t1,
            &params,
            options,
        )
    })
    .map(PyOdeSolution)
    .map_err(failure)
}

#[pyfunction(signature=(design,observations,penalty,*,max_steps=1024,rtol=1e-5,atol=1e-7))]
fn implicit_ridge(
    py: Python<'_>,
    design: &PyTensor,
    observations: &PyTensor,
    penalty: &PyTensor,
    max_steps: usize,
    rtol: f64,
    atol: f64,
) -> PyResult<PyTensor> {
    py.detach(|| {
        ad::implicit_ridge(
            &design.inner,
            &observations.inner,
            &penalty.inner,
            max_steps,
            SolveOptions { rtol, atol },
        )
    })
    .map(PyTensor::from)
    .map_err(failure)
}
