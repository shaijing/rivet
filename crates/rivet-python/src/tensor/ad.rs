use super::{PyTensor, input_error};
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyList, PyTuple},
};
use rivet_core::{self as core, Tensor};

#[derive(Clone, Copy, PartialEq)]
enum Structure {
    Single,
    Tuple,
    List,
}

fn unpack(value: &Bound<'_, PyAny>) -> PyResult<(Structure, Vec<Tensor>)> {
    if let Ok(t) = value.extract::<PyRef<'_, PyTensor>>() {
        return Ok((Structure::Single, vec![t.inner.clone()]));
    }
    let kind = if value.is_instance_of::<PyTuple>() {
        Structure::Tuple
    } else if value.is_instance_of::<PyList>() {
        Structure::List
    } else {
        return Err(PyTypeError::new_err(
            "expected a Tensor or a flat tuple or list of Tensors",
        ));
    };
    let values = value
        .try_iter()?
        .map(|x| Ok(x?.extract::<PyRef<'_, PyTensor>>()?.inner.clone()))
        .collect::<PyResult<_>>()?;
    Ok((kind, values))
}
impl Structure {
    fn read(self, value: &Bound<'_, PyAny>) -> PyResult<Vec<Tensor>> {
        let (kind, values) = unpack(value)?;
        if kind != self {
            return Err(PyValueError::new_err(
                "tangent structure must match the primal structure",
            ));
        }
        Ok(values)
    }
    fn pack(self, py: Python<'_>, values: Vec<Tensor>) -> PyResult<Py<PyAny>> {
        let mut items = values.into_iter().map(PyTensor::from);
        match self {
            Self::Single => items
                .next()
                .ok_or_else(|| PyValueError::new_err("expected one tensor"))?
                .into_py_any(py),
            Self::Tuple => Ok(PyTuple::new(py, items)?.into_any().unbind()),
            Self::List => Ok(PyList::new(py, items)?.into_any().unbind()),
        }
    }
}

struct Callback<'a, 'py> {
    f: &'a Bound<'py, PyAny>,
    output: Structure,
    error: Option<PyErr>,
}
impl<'a, 'py> Callback<'a, 'py> {
    fn new(f: &'a Bound<'py, PyAny>) -> Self {
        Self {
            f,
            output: Structure::Single,
            error: None,
        }
    }
    fn call(&mut self, xs: &[Tensor]) -> core::Result<Vec<Tensor>> {
        let result = PyTuple::new(self.f.py(), xs.iter().cloned().map(PyTensor::from))
            .and_then(|args| self.f.call1(args))
            .and_then(|y| unpack(&y));
        let (kind, values) = result.map_err(|err| {
            self.error = Some(err);
            core::Error::InvalidArgument {
                op: "autodiff",
                reason: "callback failed",
            }
        })?;
        self.output = kind;
        Ok(values)
    }
    fn finish<T>(&mut self, result: core::Result<T>) -> PyResult<T> {
        result.map_err(|e| self.error.take().unwrap_or_else(|| input_error(e)))
    }
}
type Values = Vec<Tensor>;
#[pyclass(name = "LinearMap", module = "rivet", frozen)]
struct LinearMap {
    inner: core::LinearMap<Values, Values>,
    input: Structure,
    output: Structure,
}
#[pymethods]
impl LinearMap {
    fn __call__(&self, direction: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let xs = self.input.read(direction)?;
        let ys = direction
            .py()
            .detach(|| self.inner.call(&xs))
            .map_err(input_error)?;
        self.output.pack(direction.py(), ys)
    }
    fn transpose(&self) -> Pullback {
        Pullback {
            inner: self.inner.transpose(),
            input: self.input,
            output: self.output,
        }
    }
}
#[pyclass(name = "Pullback", module = "rivet", frozen)]
struct Pullback {
    inner: core::Pullback<Values, Values>,
    input: Structure,
    output: Structure,
}
#[pymethods]
impl Pullback {
    fn __call__(&self, cotangent: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let ys = self.output.read(cotangent)?;
        let xs = cotangent
            .py()
            .detach(|| self.inner.call(&ys))
            .map_err(input_error)?;
        self.input.pack(cotangent.py(), xs)
    }
}

#[pyfunction]
fn jvp(
    f: &Bound<'_, PyAny>,
    primals: &Bound<'_, PyAny>,
    tangents: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (kind, xs) = unpack(primals)?;
    let dx = kind.read(tangents)?;
    let mut cb = Callback::new(f);
    let result = core::jvp(|x| cb.call(x), &xs, &dx);
    let (y, dy) = cb.finish(result)?;
    Ok((cb.output.pack(f.py(), y)?, cb.output.pack(f.py(), dy)?))
}
#[pyfunction]
fn linearize(f: &Bound<'_, PyAny>, primals: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, LinearMap)> {
    let (input, xs) = unpack(primals)?;
    let mut cb = Callback::new(f);
    let result = core::linearize(|x| cb.call(x), &xs);
    let (y, inner) = cb.finish(result)?;
    Ok((
        cb.output.pack(f.py(), y)?,
        LinearMap {
            inner,
            input,
            output: cb.output,
        },
    ))
}
#[pyfunction]
fn vjp(f: &Bound<'_, PyAny>, primals: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Pullback)> {
    let (input, xs) = unpack(primals)?;
    let mut cb = Callback::new(f);
    let result = core::vjp(|x| cb.call(x), &xs);
    let (y, inner) = cb.finish(result)?;
    Ok((
        cb.output.pack(f.py(), y)?,
        Pullback {
            inner,
            input,
            output: cb.output,
        },
    ))
}
#[pyfunction]
fn value_and_grad(
    f: &Bound<'_, PyAny>,
    primals: &Bound<'_, PyAny>,
) -> PyResult<(PyTensor, Py<PyAny>)> {
    let (input, xs) = unpack(primals)?;
    let mut cb = Callback::new(f);
    let result = core::value_and_grad(
        |x| {
            let mut values = cb.call(x)?;
            if let (Structure::Single, Some(y)) = (cb.output, values.pop()) {
                return Ok(y);
            }
            Err(core::Error::InvalidArgument {
                op: "grad",
                reason: "expected one scalar tensor",
            })
        },
        &xs,
    );
    let (y, g) = cb.finish(result)?;
    Ok((y.into(), input.pack(f.py(), g)?))
}
#[pyfunction]
fn grad(f: &Bound<'_, PyAny>, primals: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    value_and_grad(f, primals).map(|(_, g)| g)
}
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LinearMap>()?;
    m.add_class::<Pullback>()?;
    m.add_function(wrap_pyfunction!(jvp, m)?)?;
    m.add_function(wrap_pyfunction!(linearize, m)?)?;
    m.add_function(wrap_pyfunction!(vjp, m)?)?;
    m.add_function(wrap_pyfunction!(grad, m)?)?;
    m.add_function(wrap_pyfunction!(value_and_grad, m)?)
}
