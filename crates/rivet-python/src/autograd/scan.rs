//! Python callbacks provide step values. Rust controls iteration, shape
//! checks, ordering and stacking for both concrete tensors and IR expressions.
use super::{
    callback_error,
    ir::{PyExpr, PyTensorSpec},
};
use crate::{error::to_py_err, tensor::PyTensor};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};
use rivet_core::{
    Error, Tensor,
    autograd::{self, Expr, ScanOptions, ScanValue},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(_static_fori_loop, m)?)
}

fn failure(error: Error) -> PyErr {
    match error {
        Error::Callback(_) | Error::Autograd(_) => to_py_err(error),
        other => PyValueError::new_err(other.to_string()),
    }
}

trait Value: ScanValue {
    fn wrap(&self, py: Python<'_>) -> PyResult<Py<PyAny>>;
    fn read(&self, value: &Bound<'_, PyAny>) -> PyResult<Self>;
}
impl Value for Tensor {
    fn wrap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(Py::new(py, PyTensor::from(self.clone()))?.into_any())
    }
    fn read(&self, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<PyTensor>()?.get().inner.clone())
    }
}
impl Value for Expr {
    fn wrap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(Py::new(
            py,
            PyExpr {
                inner: self.clone(),
            },
        )?
        .into_any())
    }
    fn read(&self, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(expr) = value.cast::<PyExpr>() {
            Ok(expr.get().inner.clone())
        } else {
            self.constant(&value.cast::<PyTensor>()?.get().inner)
                .map_err(failure)
        }
    }
}

fn run_scan<T: Value>(
    f: &Bound<'_, PyAny>,
    init: &T,
    xs: &T,
    options: ScanOptions,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let py = f.py();
    let step = |carry: &T, x: &T| -> PyResult<(T, T)> {
        let pair = f.call1((carry.wrap(py)?, x.wrap(py)?))?;
        let (next, y) = pair.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
        Ok((carry.read(&next)?, carry.read(&y)?))
    };
    let (carry, ys) =
        autograd::scan_with(|c, x| step(c, x).map_err(callback_error), init, xs, options)
            .map_err(failure)?;
    Ok((carry.wrap(py)?, ys.wrap(py)?))
}

/// Scan over the leading axis. output_spec describes one output element.
/// An empty scan never calls f and defaults to the carry signature.
#[pyfunction]
#[pyo3(signature=(f,init,xs,*,length=None,reverse=false,output_spec=None))]
fn scan(
    f: &Bound<'_, PyAny>,
    init: &Bound<'_, PyAny>,
    xs: &Bound<'_, PyAny>,
    length: Option<usize>,
    reverse: bool,
    output_spec: Option<&PyTensorSpec>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    if !f.is_callable() {
        return Err(PyTypeError::new_err("scan expects a callable"));
    }
    let options = ScanOptions {
        length,
        reverse,
        output_spec: output_spec.map(|s| s.inner.clone()),
    };
    if let Ok(initial) = init.cast::<PyExpr>() {
        let anchor = &initial.get().inner;
        run_scan(f, anchor, &anchor.read(xs)?, options)
    } else if let Ok(sequence) = xs.cast::<PyExpr>() {
        let anchor = &sequence.get().inner;
        run_scan(f, &anchor.read(init)?, anchor, options)
    } else {
        run_scan(
            f,
            &init.cast::<PyTensor>()?.get().inner,
            &xs.cast::<PyTensor>()?.get().inner,
            options,
        )
    }
}

fn run_loop<T: Value>(
    lower: isize,
    upper: isize,
    body: &Bound<'_, PyAny>,
    init: &T,
) -> PyResult<Py<PyAny>> {
    let py = body.py();
    let step = |index: isize, carry: &T| -> PyResult<T> {
        init.read(&body.call1((index, carry.wrap(py)?))?)
    };
    autograd::fori_loop(
        lower,
        upper,
        |i, c| step(i, c).map_err(callback_error),
        init,
    )
    .map_err(failure)?
    .wrap(py)
}

#[pyfunction]
fn _static_fori_loop(
    lower: isize,
    upper: isize,
    body: &Bound<'_, PyAny>,
    init: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !body.is_callable() {
        return Err(PyTypeError::new_err("fori_loop expects a callable"));
    }
    if let Ok(expr) = init.cast::<PyExpr>() {
        let initial = &expr.get().inner;
        initial
            .fori_loop(lower, upper, |i, c| {
                let py = body.py();
                let step = || c.read(&body.call1((i.wrap(py)?, c.wrap(py)?))?);
                step().map_err(callback_error)
            })
            .map_err(failure)?
            .wrap(body.py())
    } else {
        run_loop(lower, upper, body, &init.cast::<PyTensor>()?.get().inner)
    }
}
