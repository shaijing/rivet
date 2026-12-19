use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};

use rivet_core::Tensor;

use crate::tensor::{PyTensor, input_error, tree::Tree};

#[derive(Clone, PartialEq)]
pub(super) enum Structure {
    Single,
    Tuple,
    List,
    Nested(Tree),
}

pub(super) fn unpack(value: &Bound<'_, PyAny>) -> PyResult<(Structure, Vec<Tensor>)> {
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
pub(super) fn unpack_output(value: &Bound<'_, PyAny>) -> PyResult<(Structure, Vec<Tensor>)> {
    match unpack(value) {
        Ok(flat) => Ok(flat),
        Err(err) => {
            let (tree, leaves) = Tree::read(value)?;
            if leaves.is_empty() {
                return Err(err);
            }
            Ok((Structure::Nested(tree), leaves))
        }
    }
}

impl Structure {
    fn read(&self, value: &Bound<'_, PyAny>) -> PyResult<Vec<Tensor>> {
        let (kind, values) = unpack_output(value)?;
        if kind != *self {
            return Err(PyValueError::new_err(
                "tangent structure must match the primal structure",
            ));
        }
        Ok(values)
    }
    pub(super) fn pack(&self, py: Python<'_>, values: Vec<Tensor>) -> PyResult<Py<PyAny>> {
        self.pack_items(py, values.into_iter().map(PyTensor::from))
    }

    pub(super) fn pack_items<'py, T: IntoPyObject<'py>>(
        &self,
        py: Python<'py>,
        mut items: impl ExactSizeIterator<Item = T>,
    ) -> PyResult<Py<PyAny>> {
        match self {
            Self::Single => items
                .next()
                .ok_or_else(|| PyValueError::new_err("expected one tensor"))?
                .into_py_any(py),
            Self::Tuple => Ok(PyTuple::new(py, items)?.into_any().unbind()),
            Self::List => Ok(PyList::new(py, items)?.into_any().unbind()),
            Self::Nested(tree) => tree.pack_items(py, items),
        }
    }
}

pub(super) struct Callback<'a, 'py> {
    f: &'a Bound<'py, PyAny>,
    pub(super) output: Structure,
    error: Option<PyErr>,
}
impl<'a, 'py> Callback<'a, 'py> {
    pub(super) fn new(f: &'a Bound<'py, PyAny>) -> Self {
        Self {
            f,
            output: Structure::Single,
            error: None,
        }
    }
    pub(super) fn call(&mut self, xs: &[Tensor]) -> rivet_core::Result<Vec<Tensor>> {
        let result = PyTuple::new(self.f.py(), xs.iter().cloned().map(PyTensor::from))
            .and_then(|args| self.f.call1(args))
            .and_then(|y| unpack_output(&y));
        let (kind, values) = result.map_err(|err| {
            self.error = Some(err);
            rivet_core::Error::InvalidArgument {
                op: "autodiff",
                reason: "callback failed",
            }
        })?;
        self.output = kind;
        Ok(values)
    }
    pub(super) fn take_error(&mut self) -> Option<PyErr> {
        self.error.take()
    }
    pub(super) fn finish<T>(&mut self, result: rivet_core::Result<T>) -> PyResult<T> {
        result.map_err(|e| self.error.take().unwrap_or_else(|| input_error(e)))
    }
}
type Values = Vec<Tensor>;
#[pyclass(name = "LinearMap", module = "rivet", frozen)]
struct LinearMap {
    inner: rivet_core::LinearMap<Values, Values>,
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
            input: self.input.clone(),
            output: self.output.clone(),
        }
    }
}
#[pyclass(name = "Pullback", module = "rivet", frozen)]
struct Pullback {
    inner: rivet_core::Pullback<Values, Values>,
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
    let result = rivet_core::jvp(|x| cb.call(x), &xs, &dx);
    let (y, dy) = cb.finish(result)?;
    Ok((cb.output.pack(f.py(), y)?, cb.output.pack(f.py(), dy)?))
}
#[pyfunction]
fn linearize(f: &Bound<'_, PyAny>, primals: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, LinearMap)> {
    let (input, xs) = unpack(primals)?;
    let mut cb = Callback::new(f);
    let result = rivet_core::linearize(|x| cb.call(x), &xs);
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
    let result = rivet_core::vjp(|x| cb.call(x), &xs);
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
    let result = rivet_core::value_and_grad(
        |x| {
            let mut values = cb.call(x)?;
            if let (Structure::Single, Some(y)) = (&cb.output, values.pop()) {
                return Ok(y);
            }
            Err(rivet_core::Error::InvalidArgument {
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
impl Structure {
    fn blocks(&self, py: Python<'_>, mut items: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        match self {
            Self::Single => items
                .pop()
                .ok_or_else(|| PyValueError::new_err("expected a derivative block")),
            Self::Tuple => Ok(PyTuple::new(py, items)?.into_any().unbind()),
            Self::List => Ok(PyList::new(py, items)?.into_any().unbind()),
            Self::Nested(tree) => tree.pack_items(py, items.into_iter()),
        }
    }
}

macro_rules! jacobian {
    ($name:ident) => {
        #[pyfunction]
        fn $name(f: &Bound<'_, PyAny>, primals: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
            let (input, xs) = unpack(primals)?;
            let mut cb = Callback::new(f);
            let result = rivet_core::$name(|x| cb.call(x), &xs);
            let rows = cb.finish(result)?;
            let items = rows
                .into_iter()
                .map(|row| input.pack(f.py(), row))
                .collect::<PyResult<_>>()?;
            cb.output.blocks(f.py(), items)
        }
    };
}
jacobian!(jacfwd);
jacobian!(jacrev);

#[pyfunction]
fn hessian(f: &Bound<'_, PyAny>, primals: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let (input, xs) = unpack(primals)?;
    let mut cb = Callback::new(f);
    let result = rivet_core::hessian(|x| cb.call(x), &xs);
    let blocks = cb.finish(result)?;
    let items = blocks
        .into_iter()
        .map(|rows| {
            let items = rows
                .into_iter()
                .map(|row| input.pack(f.py(), row))
                .collect::<PyResult<_>>()?;
            input.blocks(f.py(), items)
        })
        .collect::<PyResult<_>>()?;
    cb.output.blocks(f.py(), items)
}

fn series_terms(value: &Bound<'_, PyAny>) -> PyResult<Vec<Option<Tensor>>> {
    if !value.is_instance_of::<PyList>() && !value.is_instance_of::<PyTuple>() {
        return Err(PyTypeError::new_err(
            "expected a list or tuple of Taylor terms per input",
        ));
    }
    value
        .try_iter()?
        .map(|v| {
            Ok(v?
                .extract::<Option<PyRef<'_, PyTensor>>>()?
                .map(|x| x.inner.clone()))
        })
        .collect()
}

/// Propagate a Taylor series per input. None denotes an exact zero term. By default term k is the k-th derivative.
#[pyfunction]
#[pyo3(signature=(f,primals,series,*,factorial_scaled=true))]
fn jet(
    f: &Bound<'_, PyAny>,
    primals: &Bound<'_, PyAny>,
    series: &Bound<'_, PyAny>,
    factorial_scaled: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (input, xs) = unpack(primals)?;
    let columns = if input == Structure::Single {
        vec![series_terms(series)?]
    } else {
        series
            .try_iter()?
            .map(|v| series_terms(&v?))
            .collect::<PyResult<_>>()?
    };
    if xs.len() != columns.len() {
        return Err(PyValueError::new_err(
            "expected one Taylor series per input",
        ));
    }
    let order = columns.first().map_or(0, Vec::len);
    let mut rows = vec![Vec::new(); order];
    for column in columns {
        if column.len() != order {
            return Err(PyValueError::new_err(
                "all Taylor series must have equal order",
            ));
        }
        for (row, t) in rows.iter_mut().zip(column) {
            row.push(t);
        }
    }
    let mut cb = Callback::new(f);
    let result = rivet_core::jet_sparse(|x| cb.call(x), &xs, &rows, factorial_scaled);
    let (y, terms) = cb.finish(result)?;
    let mut columns = vec![Vec::new(); y.len()];
    for row in terms {
        for (column, t) in columns.iter_mut().zip(row) {
            column.push(t);
        }
    }
    let terms = columns
        .into_iter()
        .map(|column| Structure::List.pack(f.py(), column))
        .collect::<PyResult<_>>()?;
    Ok((cb.output.pack(f.py(), y)?, cb.output.blocks(f.py(), terms)?))
}

#[pyclass(module = "rivet", frozen, eq, hash)]
#[derive(PartialEq, Eq, Hash)]
struct JetSpec(rivet_core::JetSpec);
#[pymethods]
impl JetSpec {
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }
    #[getter]
    fn degrees(&self) -> Vec<usize> {
        self.0.degrees().to_vec()
    }
    fn bind(&self, leaves: Vec<PyRef<'_, PyTensor>>) -> PyResult<PyTensor> {
        let ts: Vec<_> = leaves.iter().map(|x| x.inner.clone()).collect();
        self.0.bind(&ts).map(PyTensor::from).map_err(input_error)
    }
}
#[pymethods]
impl PyTensor {
    fn jet_parts(&self) -> PyResult<(JetSpec, Vec<PyTensor>)> {
        let (spec, leaves) = self.inner.jet_parts().map_err(input_error)?;
        Ok((
            JetSpec(spec),
            leaves.into_iter().map(PyTensor::from).collect(),
        ))
    }
}

fn indexed_terms(v: &Bound<'_, PyAny>) -> PyResult<rivet_core::JetTerms> {
    v.cast::<PyDict>()?
        .iter()
        .map(|(n, t)| {
            Ok((
                n.extract::<usize>()?,
                t.extract::<PyRef<'_, PyTensor>>()?.inner.clone(),
            ))
        })
        .collect()
}

/// Propagate one degree-to-coefficient dictionary per input, truncated at order.
#[pyfunction]
#[pyo3(signature=(f,primals,series,order,*,factorial_scaled=false))]
fn jet_indexed(
    f: &Bound<'_, PyAny>,
    primals: &Bound<'_, PyAny>,
    series: &Bound<'_, PyAny>,
    order: usize,
    factorial_scaled: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (input, xs) = unpack(primals)?;
    let columns = if input == Structure::Single {
        vec![indexed_terms(series)?]
    } else {
        series
            .try_iter()?
            .map(|v| indexed_terms(&v?))
            .collect::<PyResult<_>>()?
    };
    let mut cb = Callback::new(f);
    let result = rivet_core::jet_indexed(|x| cb.call(x), &xs, order, &columns, factorial_scaled);
    let (y, terms) = cb.finish(result)?;
    let items = terms
        .into_iter()
        .map(|ts| {
            let d = PyDict::new(f.py());
            for (n, t) in ts {
                d.set_item(n, PyTensor::from(t))?;
            }
            Ok(d.into_any().unbind())
        })
        .collect::<PyResult<_>>()?;
    Ok((cb.output.pack(f.py(), y)?, cb.output.blocks(f.py(), items)?))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(jacfwd, m)?)?;
    m.add_function(wrap_pyfunction!(jacrev, m)?)?;
    m.add_function(wrap_pyfunction!(hessian, m)?)?;
    m.add_function(wrap_pyfunction!(jet, m)?)?;
    m.add_class::<JetSpec>()?;
    m.add_function(wrap_pyfunction!(jet_indexed, m)?)?;
    m.add_class::<LinearMap>()?;
    m.add_class::<Pullback>()?;
    m.add_function(wrap_pyfunction!(jvp, m)?)?;
    m.add_function(wrap_pyfunction!(linearize, m)?)?;
    m.add_function(wrap_pyfunction!(vjp, m)?)?;
    m.add_function(wrap_pyfunction!(grad, m)?)?;
    m.add_function(wrap_pyfunction!(value_and_grad, m)?)
}
