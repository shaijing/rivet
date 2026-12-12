use pyo3::{
    exceptions::{PyIndexError, PyOverflowError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyEllipsis, PySlice, PyTuple},
};
use rivet_core::{BackendOp, DType, Device, Error, PadMode, Tensor, TensorAllocator, TensorIndex};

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

fn device_from_name(name: &str) -> PyResult<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        _ => Err(PyValueError::new_err(format!(
            "unsupported device {name:?}"
        ))),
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

// Python clips arbitrarily large slice bounds to the platform index range.
// Keep None distinct from an explicit -1 for a backwards slice.
fn slice_bound(value: Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    match value.extract::<Option<isize>>() {
        Err(error) if error.is_instance_of::<PyOverflowError>(value.py()) => {
            Ok(Some(if value.lt(0)? { isize::MIN } else { isize::MAX }))
        }
        result => result,
    }
}

fn parse_index(index: &Bound<'_, PyAny>) -> PyResult<TensorIndex> {
    if index.is_none() {
        Ok(TensorIndex::NewAxis)
    } else if index.is_instance_of::<PyEllipsis>() {
        Ok(TensorIndex::Ellipsis)
    } else if index.is_instance_of::<PySlice>() {
        Ok(TensorIndex::Slice {
            start: slice_bound(index.getattr("start")?)?,
            stop: slice_bound(index.getattr("stop")?)?,
            step: slice_bound(index.getattr("step")?)?.unwrap_or(1),
        })
    } else if index.is_instance_of::<PyBool>() {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "boolean indexing is not supported",
        ))
    } else {
        match index.extract::<isize>() {
            Err(error) if error.is_instance_of::<PyOverflowError>(index.py()) => {
                Err(PyIndexError::new_err("tensor index out of range"))
            }
            result => result.map(TensorIndex::Index),
        }
    }
}

fn shape_error(error: Error) -> PyErr {
    match error {
        Error::InvalidInferredShape { .. }
        | Error::InvalidReshape { .. }
        | Error::IncompatibleView
        | Error::ShapeElementCountOverflow => PyValueError::new_err(error.to_string()),
        _ => to_py_err(error),
    }
}

// Convert once at the Python boundary. In particular, i64 fills must never
// pass through f64, even for noncontiguous or broadcast inputs.
macro_rules! with_scalar {
    ($dtype:expr, $object:expr, |$value:ident| $body:expr) => {{
        macro_rules! typed {
            ($scalar:expr) => {{
                let $value = $scalar;
                $body
            }};
        }
        match $dtype {
            DType::U8 => typed!($object.extract::<u8>()?),
            DType::U32 => typed!($object.extract::<u32>()?),
            DType::I16 => typed!($object.extract::<i16>()?),
            DType::I32 => typed!($object.extract::<i32>()?),
            DType::I64 => typed!($object.extract::<i64>()?),
            DType::BF16 => typed!(half::bf16::from_f64($object.extract::<f64>()?)),
            DType::F16 => typed!(half::f16::from_f64($object.extract::<f64>()?)),
            DType::F32 => typed!($object.extract::<f32>()?),
            DType::F64 => typed!($object.extract::<f64>()?),
        }
    }};
}

fn input_error(error: Error) -> PyErr {
    match error {
        Error::InvalidPaddingRank { .. }
        | Error::InvalidPadding { .. }
        | Error::InvalidBroadcast { .. }
        | Error::UnexpectedDType { .. }
        | Error::EmptyTensorForOp { .. }
        | Error::InvalidDim { .. }
        | Error::UnknownBackendOp(_) => PyValueError::new_err(error.to_string()),
        _ => shape_error(error),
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

    /// Infer at most one -1 dimension and copy only if the layout requires it.
    fn reshape(&self, py: Python<'_>, shape: Vec<i128>) -> PyResult<Self> {
        py.detach(|| self.inner.reshape_infer(&shape))
            .map(Self::from)
            .map_err(shape_error)
    }

    /// Reshape without copying. Incompatible strides raise ValueError.
    fn view(&self, shape: Vec<i128>) -> PyResult<Self> {
        self.inner
            .view_infer(&shape)
            .map(Self::from)
            .map_err(shape_error)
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

    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Self> {
        let single;
        let multiple;
        let indices: &[TensorIndex] = if let Ok(tuple) = index.cast::<PyTuple>() {
            multiple = tuple
                .iter()
                .map(|item| parse_index(&item))
                .collect::<PyResult<Vec<_>>>()?;
            &multiple
        } else {
            single = [parse_index(index)?];
            &single
        };
        let slice = || self.inner.slice(indices);
        let result = if indices
            .iter()
            .any(|i| matches!(i, TensorIndex::Slice { step, .. } if *step < 0))
        {
            index.py().detach(slice)
        } else {
            slice()
        };
        result.map(Self::from).map_err(|error| match error {
            Error::InvalidSlice { .. } => PyIndexError::new_err(error.to_string()),
            Error::ZeroSliceStep => PyValueError::new_err(error.to_string()),
            _ => to_py_err(error),
        })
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

    /// Select an index on one dimension, returning a view without that dimension.
    fn get_on_dim(&self, dim: usize, index: usize) -> PyResult<Self> {
        self.inner
            .get_on_dim(dim, index)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Return a sliding-window view with the window size as the last dimension.
    fn unfold(&self, dim: usize, size: usize, step: usize) -> PyResult<Self> {
        self.inner
            .unfold(dim, size, step)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Replace positions selected by a broadcastable nonzero uint8 mask.
    fn mask_fill(&self, py: Python<'_>, mask: &Self, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        with_scalar!(self.inner.dtype(), value, |fill| py
            .detach(|| self.inner.mask_fill(&mask.inner, fill)))
        .map(Self::from)
        .map_err(input_error)
    }

    /// Pad trailing axes with (before, after) pairs, in axis order.
    #[pyo3(signature = (padding, mode="constant", *, value=None))]
    fn pad(
        &self,
        py: Python<'_>,
        padding: Vec<(usize, usize)>,
        mode: &str,
        value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mode = match (mode, value) {
            ("constant", Some(fill)) => return self.pad_constant(py, padding, fill),
            ("constant" | "zero", None) => PadMode::Zero,
            ("reflect", None) => PadMode::Reflect,
            ("edge", None) => PadMode::Edge,
            ("reflect" | "edge" | "zero", Some(_)) => {
                return Err(PyValueError::new_err(
                    "value is only valid for constant padding",
                ));
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown padding mode {mode:?}"
                )));
            }
        };
        py.detach(|| self.inner.pad(&padding, mode))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Pad trailing axes with a scalar converted to the tensor dtype.
    fn pad_constant(
        &self,
        py: Python<'_>,
        padding: Vec<(usize, usize)>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        with_scalar!(self.inner.dtype(), value, |fill| py
            .detach(|| self.inner.pad_constant(&padding, fill)))
        .map(Self::from)
        .map_err(input_error)
    }

    fn pad_with_zeros(
        &self,
        py: Python<'_>,
        dim: usize,
        left: usize,
        right: usize,
    ) -> PyResult<Self> {
        py.detach(|| self.inner.pad_with_zeros(dim, left, right))
            .map(Self::from)
            .map_err(input_error)
    }

    fn pad_with_same(
        &self,
        py: Python<'_>,
        dim: usize,
        left: usize,
        right: usize,
    ) -> PyResult<Self> {
        py.detach(|| self.inner.pad_with_same(dim, left, right))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Check operation support on this device for the specified or current data dtype.
    #[pyo3(signature = (op, dtype=None))]
    fn supports(&self, op: &str, dtype: Option<&str>) -> PyResult<bool> {
        let op = op.parse::<BackendOp>().map_err(input_error)?;
        let dtype = dtype
            .map(dtype_from_name)
            .transpose()?
            .unwrap_or_else(|| self.inner.dtype());
        Ok(self.inner.device().supports(op, dtype))
    }

    /// Wait for outstanding work on the tensor's device.
    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.synchronize()).map_err(to_py_err)
    }

    /// Stack samples along a new leading axis, filling trailing gaps in each axis.
    #[staticmethod]
    fn stack_padded(
        py: Python<'_>,
        tensors: Vec<PyRef<'_, Self>>,
        sample_shape: Vec<usize>,
        fill: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let values: Vec<_> = tensors.into_iter().map(|t| t.inner.clone()).collect();
        let first = values
            .first()
            .ok_or_else(|| to_py_err(rivet_core::Error::EmptyTensorList))?;
        let refs: Vec<_> = values.iter().collect();
        with_scalar!(first.dtype(), fill, |value| py
            .detach(|| Tensor::stack_padded(&refs, &sample_shape, value)))
        .map(Self::from)
        .map_err(to_py_err)
    }

    /// Shift along one dimension with wraparound.
    fn roll(&self, py: Python<'_>, shift: i32, dim: usize) -> PyResult<Self> {
        py.detach(|| self.inner.roll(shift, dim))
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Compute the stable log-sum-exp over the distinct dimensions in dims.
    fn log_sum_exp(&self, py: Python<'_>, dims: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.inner.log_sum_exp(&dims))
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Return stable int64 sort indices for the last dimension, with NaNs last.
    #[pyo3(signature = (descending=false))]
    fn argsort_last_dim(&self, py: Python<'_>, descending: bool) -> PyResult<Self> {
        py.detach(|| self.inner.argsort_last_dim(descending))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn contiguous(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.contiguous())
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Copy the full backing allocation and preserve this view's layout.
    fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.copy())
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Copy just the logical values into fresh, contiguous storage.
    fn force_contiguous(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.force_contiguous())
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Return a tensor on the requested device. Currently only CPU is supported.
    fn to_device(&self, py: Python<'_>, device: &str) -> PyResult<Self> {
        let device = device_from_name(device)?;
        py.detach(|| self.inner.to_device(&device))
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Materialize logical values into new contiguous storage on the target device.
    fn copy_to(&self, py: Python<'_>, device: &str) -> PyResult<Self> {
        let device = device_from_name(device)?;
        py.detach(|| self.inner.copy_to(&device))
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn same_storage(&self, other: &Self) -> bool {
        self.inner.same_storage(&other.inner)
    }

    /// Snapshot of Rust handle and storage uniqueness, including exported views.
    fn is_uniquely_owned(&self) -> bool {
        self.inner.is_uniquely_owned()
    }

    #[getter]
    fn storage_bytes(&self) -> usize {
        self.inner.storage_bytes()
    }

    #[getter]
    fn logical_bytes(&self) -> usize {
        self.inner.logical_bytes()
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
