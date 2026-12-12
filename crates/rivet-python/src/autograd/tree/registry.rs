//! Interpreter-local exact-type registry. Each structural snapshot owns its
//! callbacks independently so replacing a registration cannot change a trace.
use super::{PyTensor, configuration};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::{PyKeyError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType},
};

const REGISTRY: &str = "_pytree_registrations";

pub(super) fn install(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(REGISTRY, PyDict::new(m.py()))?;
    m.add_function(wrap_pyfunction!(register_pytree_node, m)?)?;
    m.add_function(wrap_pyfunction!(unregister_pytree_node, m)?)?;
    m.add_function(wrap_pyfunction!(_is_pytree_node, m)?)
}

fn registry(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    Ok(py
        .import("rivet._rivet")?
        .getattr(REGISTRY)?
        .cast_into::<PyDict>()?)
}

// A registration retains the exact class. Its pointer remains unique for
// the entry's lifetime even if its metaclass overrides equality or hashing.
fn key(cls: &Bound<'_, PyType>) -> usize {
    cls.as_ptr() as usize
}

/// Register an exact class. flatten(value) returns (children, metadata).
/// unflatten(metadata, children_tuple) must return an instance of that class.
/// Metadata can contain None, bool, int, float, str, bytes, and nested tuples.
#[pyfunction]
fn register_pytree_node(
    cls: &Bound<'_, PyType>,
    flatten: &Bound<'_, PyAny>,
    unflatten: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let py = cls.py();
    if !flatten.is_callable() || !unflatten.is_callable() {
        return Err(PyTypeError::new_err(
            "flatten and unflatten must be callable",
        ));
    }
    if cls.is(py.get_type::<PyTensor>())
        || cls.is(py.get_type::<PyTuple>())
        || cls.is(py.get_type::<PyList>())
        || cls.is(py.get_type::<PyDict>())
        || cls.is(py.get_type::<PyBool>())
        || cls.is(py.get_type::<PyInt>())
        || cls.is(py.get_type::<PyFloat>())
        || cls.is(py.get_type::<PyString>())
        || cls.is(py.None().bind(py).get_type())
        || cls.is(py.import("collections")?.getattr("OrderedDict")?)
    {
        return Err(PyValueError::new_err(
            "cannot override a built-in PyTree type",
        ));
    }
    if !registry(py)?.set_default(key(cls), (cls, flatten, unflatten))? {
        return Err(PyValueError::new_err(
            "PyTree node type is already registered",
        ));
    }
    Ok(())
}

/// Remove the registration for future traces. Existing specs remain valid.
#[pyfunction]
fn unregister_pytree_node(cls: &Bound<'_, PyType>) -> PyResult<()> {
    registry(cls.py())?.del_item(key(cls)).map_err(|e| {
        if e.is_instance_of::<PyKeyError>(cls.py()) {
            PyValueError::new_err("PyTree node type is not registered")
        } else {
            e
        }
    })
}

#[pyfunction]
fn _is_pytree_node(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyTensor>() || configuration(value) {
        return Ok(false);
    }
    registry(value.py())?.contains(key(&value.get_type()))
}

fn validate_metadata(value: &Bound<'_, PyAny>, depth: usize) -> PyResult<()> {
    if configuration(value) || value.is_exact_instance_of::<PyBytes>() {
        return Ok(());
    }
    if let Ok(items) = value.cast_exact::<PyTuple>() {
        if depth >= 64 {
            return Err(PyValueError::new_err(
                "PyTree metadata must be acyclic and nested at most 64 tuples deep",
            ));
        }
        for item in items.iter() {
            validate_metadata(&item, depth + 1)?;
        }
        return Ok(());
    }
    Err(PyTypeError::new_err(
        "PyTree metadata must be immutable scalar values or nested tuples, without Tensor leaves",
    ))
}

// Python considers True, 1, and 1.0 equal. Distinguish them in static
// metadata because the user's reconstruction can depend on the type.
fn same_metadata(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    if a.is(b) {
        return Ok(true);
    }
    if !a.get_type().is(b.get_type()) {
        return Ok(false);
    }
    if let Ok(xs) = a.cast_exact::<PyTuple>() {
        let ys = b.cast_exact::<PyTuple>()?;
        if xs.len() != ys.len() {
            return Ok(false);
        }
        for (x, y) in xs.iter().zip(ys.iter()) {
            if !same_metadata(&x, &y)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if a.is_exact_instance_of::<PyFloat>() {
        return Ok(a.extract::<f64>()?.to_bits() == b.extract::<f64>()?.to_bits());
    }
    a.eq(b)
}

pub(crate) struct Registration {
    cls: Py<PyType>,
    flatten: Py<PyAny>,
    unflatten: Py<PyAny>,
}

impl Registration {
    pub(crate) fn identity(&self) -> [usize; 3] {
        [
            self.cls.as_ptr().addr(),
            self.flatten.as_ptr().addr(),
            self.unflatten.as_ptr().addr(),
        ]
    }
    pub(super) fn copy(&self, py: Python<'_>) -> Self {
        Self {
            cls: self.cls.clone_ref(py),
            flatten: self.flatten.clone_ref(py),
            unflatten: self.unflatten.clone_ref(py),
        }
    }

    pub(super) fn lookup(value: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        let Some(entry) = registry(value.py())?.get_item(key(&value.get_type()))? else {
            return Ok(None);
        };
        let (cls, flatten, unflatten) = entry.extract()?;
        Ok(Some(Self {
            cls,
            flatten,
            unflatten,
        }))
    }

    pub(super) fn flatten<'py>(
        &self,
        value: &Bound<'py, PyAny>,
        expected: Option<&Py<PyAny>>,
    ) -> PyResult<(Bound<'py, PyTuple>, Py<PyAny>)> {
        let py = value.py();
        if !value.get_type().is(self.cls.bind(py)) {
            return Err(PyTypeError::new_err(
                "seed type must match the registered PyTree node type",
            ));
        }
        let pair = self.flatten.bind(py).call1((value,))?;
        let pair = pair
            .cast_exact::<PyTuple>()
            .ok()
            .filter(|p| p.len() == 2)
            .ok_or_else(|| {
                PyTypeError::new_err("PyTree flatten must return (children, metadata)")
            })?;
        let metadata = pair.get_item(1)?;
        validate_metadata(&metadata, 0)?;
        if let Some(expected) = expected
            && !same_metadata(expected.bind(py), &metadata)?
        {
            return Err(PyValueError::new_err(
                "seed metadata must match the registered PyTree node metadata",
            ));
        }
        let children = py
            .get_type::<PyTuple>()
            .call1((pair.get_item(0)?,))?
            .cast_into::<PyTuple>()?;
        Ok((children, metadata.unbind()))
    }

    pub(super) fn rebuild(
        &self,
        py: Python<'_>,
        metadata: &Py<PyAny>,
        children: Vec<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let value = self
            .unflatten
            .bind(py)
            .call1((metadata, PyTuple::new(py, children)?))?;
        if !value.get_type().is(self.cls.bind(py)) {
            return Err(PyTypeError::new_err(
                "PyTree unflatten must return the registered node type",
            ));
        }
        Ok(value.unbind())
    }

    pub(super) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cls)?;
        visit.call(&self.flatten)?;
        visit.call(&self.unflatten)
    }
}
