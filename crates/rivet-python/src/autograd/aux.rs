//! Snapshot built-in containers while the GIL is held. Only immutable scalar
//! leaves can cross the callback boundary as opaque Python objects.
use crate::tensor::PyTensor;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use rivet_core::{Tensor, autograd::DetachAux};

pub(super) enum Aux {
    Value(Py<PyAny>),
    Tensor(Tensor),
    Tuple(Vec<Self>),
    List(Vec<Self>),
    Dict(Vec<(String, Self)>),
}

impl DetachAux for Aux {
    fn detach_aux(self) -> Self {
        match self {
            Self::Tensor(t) => Self::Tensor(t.detach_aux()),
            Self::Tuple(items) => Self::Tuple(items.detach_aux()),
            Self::List(items) => Self::List(items.detach_aux()),
            Self::Dict(items) => Self::Dict(items.detach_aux()),
            Self::Value(_) => self,
        }
    }
}

impl Aux {
    pub(super) fn parse(
        obj: &Bound<'_, PyAny>,
        parents: &mut Vec<*mut pyo3::ffi::PyObject>,
    ) -> PyResult<Self> {
        if let Ok(t) = obj.cast::<PyTensor>() {
            return Ok(Self::Tensor(t.get().inner.clone()));
        }
        if obj.is_none()
            || obj.is_exact_instance_of::<PyBool>()
            || obj.is_exact_instance_of::<PyInt>()
            || obj.is_exact_instance_of::<PyFloat>()
            || obj.is_exact_instance_of::<PyString>()
        {
            return Ok(Self::Value(obj.clone().unbind()));
        }
        if parents.contains(&obj.as_ptr()) || parents.len() >= 64 {
            return Err(PyValueError::new_err(
                "aux must be acyclic and nested at most 64 containers deep",
            ));
        }
        parents.push(obj.as_ptr());
        let result = if let Ok(items) = obj.cast_exact::<PyTuple>() {
            Self::Tuple(
                items
                    .iter()
                    .map(|v| Self::parse(&v, parents))
                    .collect::<PyResult<_>>()?,
            )
        } else if let Ok(items) = obj.cast_exact::<PyList>() {
            Self::List(
                items
                    .iter()
                    .map(|v| Self::parse(&v, parents))
                    .collect::<PyResult<_>>()?,
            )
        } else if let Ok(items) = obj.cast_exact::<PyDict>() {
            Self::Dict(
                items
                    .iter()
                    .map(|(k, v)| {
                        let key = k.cast_exact::<PyString>().map_err(|_| {
                            PyTypeError::new_err("aux dictionary keys must be strings")
                        })?;
                        Ok((key.to_str()?.to_owned(), Self::parse(&v, parents)?))
                    })
                    .collect::<PyResult<_>>()?,
            )
        } else {
            return Err(PyTypeError::new_err(
                "aux accepts Tensor, None, bool, int, float, str, tuple, list or dict with string keys",
            ));
        };
        parents.pop();
        Ok(result)
    }

    pub(super) fn into_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = |items: Vec<Self>| {
            items
                .into_iter()
                .map(|v| v.into_python(py))
                .collect::<PyResult<Vec<_>>>()
        };
        match self {
            Self::Value(v) => Ok(v),
            Self::Tensor(t) => Ok(Py::new(py, PyTensor::from(t))?.into_any()),
            Self::Tuple(items) => Ok(PyTuple::new(py, values(items)?)?.into_any().unbind()),
            Self::List(items) => Ok(PyList::new(py, values(items)?)?.into_any().unbind()),
            Self::Dict(items) => {
                let dict = PyDict::new(py);
                for (k, v) in items {
                    dict.set_item(k, v.into_python(py)?)?;
                }
                Ok(dict.into_any().unbind())
            }
        }
    }
}
