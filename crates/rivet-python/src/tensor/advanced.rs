use super::*;
use pyo3::types::PyList;
use rivet_core::{AdvancedIndex, TensorDimIter};

fn index_error(error: Error) -> PyErr {
    match error {
        Error::InvalidSlice { .. } | Error::InvalidIndex { .. } | Error::NegativeIndex { .. } => {
            PyIndexError::new_err(error.to_string())
        }
        Error::ZeroSliceStep
        | Error::InvalidRank { .. }
        | Error::ShapeMismatch { .. }
        | Error::ShapeMismatchBinary { .. }
        | Error::DTypeMismatch { .. }
        | Error::UnsupportedDTypeForOp { .. } => PyValueError::new_err(error.to_string()),
        _ => input_error(error),
    }
}

pub(crate) fn basic_key(index: &Bound<'_, PyAny>) -> PyResult<Vec<TensorIndex>> {
    if let Ok(tuple) = index.cast::<PyTuple>() {
        tuple.iter().map(|key| parse_index(&key)).collect()
    } else {
        Ok(vec![parse_index(index)?])
    }
}

// Own the handles before releasing Python, including those from tuple items.
enum Key {
    Basic(TensorIndex),
    Array(Tensor),
}

pub(super) fn is_array_key(index: &Bound<'_, PyAny>) -> bool {
    index.is_instance_of::<PyTensor>() || index.is_instance_of::<PyList>()
}

pub(super) fn getitem(tensor: &Tensor, index: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    with_indices(index, |indices| {
        index
            .py()
            .detach(|| tensor.advanced_index(indices))
            .map(PyTensor::from)
            .map_err(index_error)
    })
}

pub(crate) fn with_indices<R>(
    index: &Bound<'_, PyAny>,
    f: impl FnOnce(&[AdvancedIndex<'_>]) -> PyResult<R>,
) -> PyResult<R> {
    let parse = |key: &Bound<'_, PyAny>| {
        if let Ok(t) = key.cast::<PyTensor>() {
            Ok(Key::Array(t.get().inner.clone()))
        } else if key.is_instance_of::<PyList>() {
            let mut tensor = PyTensor::new(key.py(), key, None, None)?.inner;
            // Empty lists infer a float dtype in NumPy but denote an empty
            // integer selection. Never truncate nonempty float coordinates.
            if tensor.elem_count() == 0 {
                tensor = tensor.to_dtype(DType::I64).map_err(index_error)?;
            } else if !tensor.dtype().is_int() {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "index lists require integers or booleans",
                ));
            }
            Ok(Key::Array(tensor))
        } else {
            parse_index(key).map(Key::Basic)
        }
    };
    let keys = if let Ok(tuple) = index.cast::<PyTuple>() {
        tuple
            .iter()
            .map(|key| parse(&key))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        vec![parse(index)?]
    };
    let indices = keys
        .iter()
        .map(|key| match key {
            Key::Array(t) => AdvancedIndex::Tensor(t),
            Key::Basic(i) => AdvancedIndex::Basic(*i),
        })
        .collect::<Vec<_>>();
    f(&indices)
}

fn dims(value: &Bound<'_, PyAny>) -> PyResult<Vec<isize>> {
    if let Ok(dim) = value.extract::<isize>() {
        Ok(vec![dim])
    } else {
        value.extract()
    }
}

pub(super) fn roll(
    tensor: &Tensor,
    shift: &Bound<'_, PyAny>,
    dim: &Bound<'_, PyAny>,
) -> PyResult<PyTensor> {
    if let (Ok(s), Ok(d)) = (shift.extract::<i32>(), dim.extract::<isize>()) {
        let axis = tensor.normalize_axis(d).map_err(to_py_err)?;
        return shift
            .py()
            .detach(|| tensor.roll(s, axis))
            .map(PyTensor::from)
            .map_err(to_py_err);
    }
    let axes = dims(dim)?;
    let shifts = if let Ok(s) = shift.extract::<i32>() {
        vec![s; axes.len()]
    } else {
        shift.extract::<Vec<i32>>()?
    };
    shift
        .py()
        .detach(|| tensor.roll_dims(&shifts, &axes))
        .map(PyTensor::from)
        .map_err(index_error)
}

#[pyclass(module = "rivet", name = "_TensorDimIter")]
struct PyDimIter {
    iter: TensorDimIter,
}

#[pymethods]
impl PyDimIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self) -> PyResult<Option<PyTensor>> {
        self.iter
            .next()
            .transpose()
            .map(|item| item.map(PyTensor::from))
            .map_err(index_error)
    }
    fn __length_hint__(&self) -> usize {
        self.iter.len()
    }
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(size,dim=0))]
    fn split(&self, py: Python<'_>, size: usize, dim: isize) -> PyResult<Vec<Self>> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.split(size, dim))
            .map(|parts| parts.into_iter().map(Self::from).collect())
            .map_err(index_error)
    }

    #[pyo3(signature=(sizes,dim=0))]
    fn split_with_sizes(
        &self,
        py: Python<'_>,
        sizes: Vec<usize>,
        dim: isize,
    ) -> PyResult<Vec<Self>> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.split_with_sizes(&sizes, dim))
            .map(|parts| parts.into_iter().map(Self::from).collect())
            .map_err(index_error)
    }

    fn swap_dims(&self, a: isize, b: isize) -> PyResult<Self> {
        self.inner
            .swap_dims(axis(&self.inner, a)?, axis(&self.inner, b)?)
            .map(Self::from)
            .map_err(index_error)
    }

    fn movedim(&self, source: &Bound<'_, PyAny>, destination: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.movedims(dims(source)?, dims(destination)?)
    }

    fn movedims(&self, source: Vec<isize>, destination: Vec<isize>) -> PyResult<Self> {
        self.inner
            .movedims(&source, &destination)
            .map(Self::from)
            .map_err(index_error)
    }

    fn squeeze_dims(&self, dims: Vec<isize>) -> PyResult<Self> {
        self.inner
            .squeeze_dims(&dims)
            .map(Self::from)
            .map_err(index_error)
    }

    fn unsqueeze_dims(&self, dims: Vec<isize>) -> PyResult<Self> {
        self.inner
            .unsqueeze_dims(&dims)
            .map(Self::from)
            .map_err(index_error)
    }

    #[pyo3(signature=(dim=0))]
    fn iter_dim(&self, dim: isize) -> PyResult<PyDimIter> {
        self.inner
            .iter_dim(axis(&self.inner, dim)?)
            .map(|iter| PyDimIter { iter })
            .map_err(index_error)
    }

    fn repeat_dim(&self, py: Python<'_>, dim: isize, times: usize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.repeat_dim(dim, times))
            .map(Self::from)
            .map_err(index_error)
    }

    #[pyo3(signature=(repeats,dim=0))]
    fn repeat_interleave(
        &self,
        py: Python<'_>,
        repeats: &Bound<'_, PyAny>,
        dim: isize,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        if let Ok(counts) = repeats.cast::<Self>() {
            let counts = &counts.get().inner;
            py.detach(|| self.inner.repeat_interleave_counts(counts, dim))
        } else if repeats.hasattr("__index__")? {
            let count = repeats.extract::<usize>()?;
            py.detach(|| self.inner.repeat_interleave(count, dim))
        } else {
            let counts = repeats.extract::<Vec<i64>>()?;
            py.detach(|| {
                let n = counts.len();
                let counts = Tensor::from_vec(counts, n, self.inner.device())?;
                self.inner.repeat_interleave_counts(&counts, dim)
            })
        }
        .map(Self::from)
        .map_err(index_error)
    }

    fn roll_dims(&self, py: Python<'_>, shifts: Vec<i32>, dims: Vec<isize>) -> PyResult<Self> {
        py.detach(|| self.inner.roll_dims(&shifts, &dims))
            .map(Self::from)
            .map_err(index_error)
    }

    fn slice_assign(
        &self,
        py: Python<'_>,
        index: &Bound<'_, PyAny>,
        source: &Self,
    ) -> PyResult<Self> {
        let keys = basic_key(index)?;
        py.detach(|| self.inner.slice_assign(&keys, &source.inner))
            .map(Self::from)
            .map_err(index_error)
    }

    fn slice_fill(
        &self,
        py: Python<'_>,
        index: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let keys = basic_key(index)?;
        with_scalar!(self.inner.dtype(), value, |fill| py
            .detach(|| self.inner.slice_fill(&keys, fill)))
        .map(Self::from)
        .map_err(index_error)
    }

    #[pyo3(signature=(indexes,dim=0))]
    fn take(&self, py: Python<'_>, indexes: &Self, dim: isize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.take(&indexes.inner, dim))
            .map(Self::from)
            .map_err(index_error)
    }

    fn gather_nd(&self, py: Python<'_>, indexes: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.gather_nd(&indexes.inner))
            .map(Self::from)
            .map_err(index_error)
    }

    #[pyo3(signature=(indexes,source,*,add=false))]
    fn scatter_nd(
        &self,
        py: Python<'_>,
        indexes: &Self,
        source: &Self,
        add: bool,
    ) -> PyResult<Self> {
        py.detach(|| self.inner.scatter_nd(&indexes.inner, &source.inner, add))
            .map(Self::from)
            .map_err(index_error)
    }

    #[pyo3(signature=(indexes,source,dim=0))]
    fn select_assign(
        &self,
        py: Python<'_>,
        indexes: &Self,
        source: &Self,
        dim: isize,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.select_assign(&indexes.inner, &source.inner, dim))
            .map(Self::from)
            .map_err(index_error)
    }
}
