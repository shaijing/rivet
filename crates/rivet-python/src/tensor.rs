use pyo3::{
    exceptions::{PyIndexError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use rivet_core::{DType, Device, Tensor, TensorAllocator};

use crate::{
    dlpack::PyDLPackTensor,
    error::to_py_err,
    numpy::{tensor_from_numpy, tensor_to_numpy},
};

#[pyclass(name = "Tensor", module = "rivet", frozen)]
pub(crate) struct PyTensor {
    pub(crate) inner: Tensor,
}

/// Return the allocator selected for Rivet-owned tensor storage.
#[pyfunction]
pub(crate) fn tensor_allocator() -> &'static str {
    TensorAllocator.name()
}

impl From<Tensor> for PyTensor {
    fn from(inner: Tensor) -> Self {
        Self { inner }
    }
}

fn dtype_from_name(name: &str) -> PyResult<DType> {
    [
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::BF16,
        DType::F16,
        DType::F32,
        DType::F64,
    ]
    .into_iter()
    .find(|dtype| dtype.name() == name)
    .ok_or_else(|| PyValueError::new_err(format!("unsupported tensor dtype {name:?}")))
}

pub(crate) fn is_tensor(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<PyTensor>()
}

pub(crate) fn tensor_input(value: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    if let Ok(tensor) = value.extract::<PyRef<'_, PyTensor>>() {
        Ok(tensor.inner.clone())
    } else {
        tensor_from_numpy(value)
    }
}

pub(crate) fn tensor_output(py: Python<'_>, tensor: Tensor, native: bool) -> PyResult<Py<PyAny>> {
    if native {
        Ok(Py::new(py, PyTensor::from(tensor))?.into_any())
    } else {
        tensor_to_numpy(py, tensor)
    }
}

pub(crate) fn tensor_matmul(
    lhs: &Tensor,
    rhs: &Tensor,
    broadcast: bool,
) -> rivet_core::Result<Tensor> {
    if broadcast && (lhs.rank() > 2 || rhs.rank() > 2) {
        lhs.broadcast_matmul(rhs)
    } else {
        lhs.matmul(rhs)
    }
}

#[pymethods]
impl PyTensor {
    /// Create a CPU tensor from array-like values or an existing Rivet Tensor.
    #[new]
    #[pyo3(signature = (data, *, dtype=None))]
    fn new(py: Python<'_>, data: &Bound<'_, PyAny>, dtype: Option<&str>) -> PyResult<Self> {
        if let Ok(tensor) = data.extract::<PyRef<'_, PyTensor>>() {
            let tensor = tensor.inner.clone();
            return match dtype {
                Some(dtype) => {
                    let dtype = dtype_from_name(dtype)?;
                    py.detach(move || tensor.to_dtype(dtype))
                        .map(Self::from)
                        .map_err(to_py_err)
                }
                None => Ok(tensor.into()),
            };
        }
        let kwargs = PyDict::new(py);
        if let Some(dtype) = dtype {
            kwargs.set_item("dtype", dtype_from_name(dtype)?.name())?;
        }
        let array = py
            .import("numpy")?
            .getattr("asarray")?
            .call((data,), Some(&kwargs))?;
        Self::from_numpy(&array)
    }

    /// Copy a NumPy array into aligned, Rust-owned CPU storage.
    #[staticmethod]
    fn from_numpy(array: &Bound<'_, PyAny>) -> PyResult<Self> {
        tensor_from_numpy(array).map(Self::from)
    }

    #[staticmethod]
    #[pyo3(signature = (shape, *, dtype="float32"))]
    fn zeros(py: Python<'_>, shape: Vec<usize>, dtype: &str) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(move || Tensor::zeros(shape, dtype, &Device::Cpu))
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[staticmethod]
    #[pyo3(signature = (shape, *, dtype="float32"))]
    fn ones(py: Python<'_>, shape: Vec<usize>, dtype: &str) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(move || Tensor::ones(shape, dtype, &Device::Cpu))
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.dims().iter().copied())
    }

    /// Strides in elements.
    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.stride().iter().copied())
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }

    #[getter]
    fn device(&self) -> &'static str {
        "cpu"
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.rank()
    }

    #[getter]
    fn size(&self) -> usize {
        self.inner.elem_count()
    }

    fn __len__(&self) -> PyResult<usize> {
        self.inner
            .dims()
            .first()
            .copied()
            .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("len() of a scalar tensor"))
    }

    fn __repr__(&self) -> String {
        format!(
            "Tensor(shape={:?}, dtype='{}', device='cpu')",
            self.inner.dims(),
            self.dtype()
        )
    }

    fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    fn reshape(&self, py: Python<'_>, shape: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.inner.reshape(shape))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn transpose(&self, dim0: usize, dim1: usize) -> PyResult<Self> {
        self.inner
            .transpose(dim0, dim1)
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn permute(&self, axes: Vec<usize>) -> PyResult<Self> {
        self.inner.permute(&axes).map(Self::from).map_err(to_py_err)
    }

    fn narrow(&self, dim: usize, start: usize, length: usize) -> PyResult<Self> {
        self.inner
            .narrow(dim, start, length)
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn __getitem__(&self, index: isize) -> PyResult<Self> {
        let size = self.__len__()?;
        let index = if index < 0 {
            size.checked_sub(index.unsigned_abs())
        } else {
            Some(index as usize)
        };
        let index = index
            .filter(|index| *index < size)
            .ok_or_else(|| PyIndexError::new_err("tensor index out of range"))?;
        self.inner.get(index).map(Self::from).map_err(to_py_err)
    }

    fn broadcast_to(&self, shape: Vec<usize>) -> PyResult<Self> {
        self.inner
            .broadcast_as(shape)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Select slices along a dimension using a one-dimensional integer tensor.
    fn index_select(&self, py: Python<'_>, indexes: &Self, dim: usize) -> PyResult<Self> {
        py.detach(|| self.inner.index_select(&indexes.inner, dim))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn contiguous(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.contiguous())
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn astype(&self, py: Python<'_>, dtype: &str) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.inner.to_dtype(dtype))
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[staticmethod]
    #[pyo3(signature = (tensors, dim=0))]
    fn stack(py: Python<'_>, tensors: Vec<PyRef<'_, Self>>, dim: usize) -> PyResult<Self> {
        let values: Vec<_> = tensors
            .into_iter()
            .map(|tensor| tensor.inner.clone())
            .collect();
        py.detach(move || Tensor::stack(&values.iter().collect::<Vec<_>>(), dim))
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[staticmethod]
    #[pyo3(signature = (tensors, dim=0))]
    fn cat(py: Python<'_>, tensors: Vec<PyRef<'_, Self>>, dim: usize) -> PyResult<Self> {
        let values: Vec<_> = tensors
            .into_iter()
            .map(|tensor| tensor.inner.clone())
            .collect();
        py.detach(move || Tensor::cat(&values.iter().collect::<Vec<_>>(), dim))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn __add__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.broadcast_add(&rhs.inner))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn __sub__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.broadcast_sub(&rhs.inner))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.broadcast_mul(&rhs.inner))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn __truediv__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.broadcast_div(&rhs.inner))
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (rhs, *, broadcast=true))]
    fn matmul(&self, py: Python<'_>, rhs: &Self, broadcast: bool) -> PyResult<Self> {
        py.detach(|| tensor_matmul(&self.inner, &rhs.inner, broadcast))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn __matmul__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        self.matmul(py, rhs, true)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false))]
    fn sum(&self, py: Python<'_>, dim: Option<usize>, keepdim: bool) -> PyResult<Self> {
        py.detach(|| match dim {
            Some(dim) if keepdim => self.inner.sum_keepdim(dim),
            Some(dim) => self.inner.sum(dim),
            None => {
                let scalar = self.inner.sum_all()?;
                if keepdim {
                    scalar.reshape(vec![1; self.inner.rank()])
                } else {
                    Ok(scalar)
                }
            }
        })
        .map(Self::from)
        .map_err(to_py_err)
    }

    #[pyo3(signature = (dim, *, keepdim=false))]
    fn min(&self, py: Python<'_>, dim: usize, keepdim: bool) -> PyResult<Self> {
        py.detach(|| {
            if keepdim {
                self.inner.min_keepdim(dim)
            } else {
                self.inner.min(dim)
            }
        })
        .map(Self::from)
        .map_err(to_py_err)
    }

    #[pyo3(signature = (dim, *, keepdim=false))]
    fn max(&self, py: Python<'_>, dim: usize, keepdim: bool) -> PyResult<Self> {
        py.detach(|| {
            if keepdim {
                self.inner.max_keepdim(dim)
            } else {
                self.inner.max(dim)
            }
        })
        .map(Self::from)
        .map_err(to_py_err)
    }

    #[pyo3(signature = (dim, *, keepdim=false))]
    fn argmin(&self, py: Python<'_>, dim: usize, keepdim: bool) -> PyResult<Self> {
        py.detach(|| {
            if keepdim {
                self.inner.argmin_keepdim(dim)
            } else {
                self.inner.argmin(dim)
            }
        })
        .map(Self::from)
        .map_err(to_py_err)
    }

    #[pyo3(signature = (dim, *, keepdim=false))]
    fn argmax(&self, py: Python<'_>, dim: usize, keepdim: bool) -> PyResult<Self> {
        py.detach(|| {
            if keepdim {
                self.inner.argmax_keepdim(dim)
            } else {
                self.inner.argmax(dim)
            }
        })
        .map(Self::from)
        .map_err(to_py_err)
    }

    #[pyo3(signature = (dim, *, keepdim=false))]
    fn mean(&self, py: Python<'_>, dim: usize, keepdim: bool) -> PyResult<Self> {
        py.detach(|| {
            if keepdim {
                self.inner.mean_keepdim(dim)
            } else {
                self.inner.mean(dim)
            }
        })
        .map(Self::from)
        .map_err(to_py_err)
    }

    #[pyo3(signature = (dim, *, keepdim=false))]
    fn var(&self, py: Python<'_>, dim: usize, keepdim: bool) -> PyResult<Self> {
        py.detach(|| {
            if keepdim {
                self.inner.var_keepdim(dim)
            } else {
                self.inner.var(dim)
            }
        })
        .map(Self::from)
        .map_err(to_py_err)
    }

    /// Compute cumulative sums along a dimension, preserving the dtype.
    fn cumsum(&self, py: Python<'_>, dim: usize) -> PyResult<Self> {
        py.detach(|| self.inner.cumsum(dim))
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Borrow the tensor's CPU allocation as a read-only NumPy view.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        tensor_to_numpy(py, self.inner.clone())
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let array = self.numpy(py)?;
        if dtype.is_none() && copy != Some(true) {
            return Ok(array);
        }
        let kwargs = PyDict::new(py);
        if let Some(dtype) = dtype {
            kwargs.set_item("dtype", dtype)?;
        }
        if let Some(copy) = copy {
            kwargs.set_item("copy", copy)?;
        }
        Ok(py
            .import("numpy")?
            .getattr("asarray")?
            .call((array,), Some(&kwargs))?
            .unbind())
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (crate::dlpack::DL_DEVICE_CPU, 0)
    }

    #[pyo3(signature = (stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<i64>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        PyDLPackTensor::new(self.inner.clone()).export_shared(
            py,
            stream,
            max_version,
            dl_device,
            copy,
        )
    }
}
