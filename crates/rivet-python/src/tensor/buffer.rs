//! Python keeps a NumPy view alive. Every Rust borrow ends before the
//! method returns, including when Python retains a returned flat view.
use super::{PyHostBuffer, PyTensor, dtype_from_name};
use crate::numpy::tensor_to_numpy;
use half::{bf16, f16};
use numpy::{
    PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};
use rivet_core::{BufferMut, BufferRef, DType};

fn invalid(err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(err.to_string())
}

struct Dense {
    array: Py<PyAny>,
    shape: Vec<usize>,
    dtype: DType,
    len: usize,
}
impl Dense {
    fn new(source: &Bound<'_, PyAny>, mutable: bool) -> PyResult<Self> {
        source.cast::<PyUntypedArray>()?;
        // A separate view fixes the shape even if the caller reshapes its array.
        let view = source.call_method0("view")?;
        let array = view.cast::<PyUntypedArray>()?;
        if !array.is_c_contiguous() || !array.is_aligned() {
            return Err(invalid("expected an aligned C-contiguous array"));
        }
        if array.dtype().is_native_byteorder() == Some(false) {
            return Err(invalid("expected native byte order"));
        }
        let dtype = dtype_from_name(&array.dtype().getattr("name")?.extract::<String>()?)?;
        let shape = array.shape().to_vec();
        macro_rules! validate {
            ($ty:ty,$kind:ident) => {
                if dtype == DType::$kind {
                    let a = view.cast::<PyArrayDyn<$ty>>()?;
                    let len = if mutable {
                        let mut write = a.try_readwrite().map_err(invalid)?;
                        let buffer = BufferMut::new(write.as_slice_mut().map_err(invalid)?, &shape)
                            .map_err(invalid)?;
                        buffer.len()
                    } else {
                        let read = a.try_readonly().map_err(invalid)?;
                        let buffer = BufferRef::new(read.as_slice().map_err(invalid)?, &shape)
                            .map_err(invalid)?;
                        buffer.len()
                    };
                    if !mutable {
                        view.call_method1("setflags", (false,))?;
                    }
                    return Ok(Self {
                        array: view.unbind(),
                        dtype,
                        shape,
                        len,
                    });
                }
            };
        }
        rivet_core::host::for_each_dtype!(validate);
        Err(invalid("unsupported buffer dtype"))
    }

    fn flat(&self, py: Python<'_>, mutable: bool) -> PyResult<Py<PyAny>> {
        let flat = self.array.bind(py).call_method1("reshape", (-1,))?;
        if !mutable {
            flat.call_method1("setflags", (false,))?;
        }
        Ok(flat.unbind())
    }
}

/// Read-only dense view of a NumPy array or contiguous CPU tensor.
#[pyclass(name = "BufferRef", module = "rivet", frozen)]
pub(crate) struct PyBufferRef(Dense);

/// Dense view of writable NumPy storage. Mutations update the source array.
#[pyclass(name = "BufferMut", module = "rivet", frozen)]
pub(crate) struct PyBufferMut(Dense);

macro_rules! methods {
    ($class:ident, $($body:item),* $(,)?) => {
        #[pymethods]
        impl $class {
            #[getter]
            fn dtype(&self) -> &'static str {
                self.0.dtype.name()
            }
            #[getter]
            fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, &self.0.shape)
            }
            #[getter]
            fn rank(&self) -> usize {
                self.0.shape.len()
            }
            #[getter]
            fn nbytes(&self) -> usize {
                self.0.len * self.0.dtype.size_in_bytes()
            }
            fn __len__(&self) -> usize {
                self.0.len
            }
            fn is_empty(&self) -> bool {
                self.0.len == 0
            }
            fn as_slice(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                self.0.flat(py, false)
            }
            $($body)*
        }
    };
}

methods!(
    PyBufferRef,
    #[new]
    fn new(source: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(t) = source.cast::<PyTensor>() {
            let array = tensor_to_numpy(source.py(), t.borrow().inner.clone())?;
            return Dense::new(array.bind(source.py()), false).map(Self);
        }
        Dense::new(source, false).map(Self)
    }
);

impl PyBufferRef {
    pub(super) fn from_host(
        py: Python<'_>,
        buffer: &PyHostBuffer,
        shape: Vec<usize>,
    ) -> PyResult<Self> {
        let tensor = buffer.0.to_tensor(shape).map_err(invalid)?;
        let array = tensor_to_numpy(py, tensor)?;
        Dense::new(array.bind(py), false).map(Self)
    }
}

methods!(
    PyBufferMut,
    #[new]
    fn new(source: &Bound<'_, PyAny>) -> PyResult<Self> {
        Dense::new(source, true).map(Self)
    },
    fn as_ref(&self, py: Python<'_>) -> PyResult<PyBufferRef> {
        Dense::new(self.0.array.bind(py), false).map(PyBufferRef)
    },
    fn as_mut_slice(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.0.flat(py, true)
    },
    fn copy_from(&self, py: Python<'_>, source: &PyBufferRef) -> PyResult<()> {
        if self.0.dtype != source.0.dtype {
            return Err(invalid("buffer dtype mismatch"));
        }
        macro_rules! copy {
            ($ty:ty,$kind:ident) => {
                if self.0.dtype == DType::$kind {
                    let src = source.0.array.bind(py).cast::<PyArrayDyn<$ty>>()?;
                    let dst = self.0.array.bind(py).cast::<PyArrayDyn<$ty>>()?;
                    let a = src.data().addr();
                    let b = dst.data().addr();
                    if source.nbytes() != 0
                        && self.nbytes() != 0
                        && a < b.saturating_add(self.nbytes())
                        && b < a.saturating_add(source.nbytes())
                    {
                        return Err(invalid("source and destination buffers overlap"));
                    }
                    let read = src.try_readonly().map_err(invalid)?;
                    let mut write = dst.try_readwrite().map_err(invalid)?;
                    let from = BufferRef::new(read.as_slice().map_err(invalid)?, &source.0.shape)
                        .map_err(invalid)?;
                    let mut to =
                        BufferMut::new(write.as_slice_mut().map_err(invalid)?, &self.0.shape)
                            .map_err(invalid)?;
                    return to.copy_from(from).map_err(invalid);
                }
            };
        }
        rivet_core::host::for_each_dtype!(copy);
        Err(invalid("unsupported buffer dtype"))
    }
);
