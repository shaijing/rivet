use pyo3::{
    exceptions::{PyIndexError, PyOverflowError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyEllipsis, PySlice, PyTuple},
};

use rivet_core::{
    DType, Device, Error, OpId, PadMode, RangeElement, Tensor, TensorAllocator, TensorIndex,
};

use crate::{
    dlpack::PyDLPackTensor,
    error::to_py_err,
    numpy::{tensor_from_numpy, tensor_to_numpy},
};

#[pyclass(name = "Tensor", module = "rivet", frozen)]
pub(crate) struct PyTensor {
    pub(crate) inner: Tensor,
}

/// Shared dense host storage. Create one with Tensor.host_buffer().
#[pyclass(name = "HostBuffer", module = "rivet", frozen)]
pub(crate) struct PyHostBuffer(rivet_core::HostBuffer);

#[pymethods]
impl PyHostBuffer {
    fn __len__(&self) -> usize {
        self.0.storage().len()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.0.storage().dtype().name()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.0.storage().nbytes()
    }

    #[getter]
    fn alignment(&self) -> usize {
        self.0.storage().base_alignment()
    }

    fn as_buffer_ref(&self, py: Python<'_>, shape: Vec<usize>) -> PyResult<buffer::PyBufferRef> {
        buffer::PyBufferRef::from_host(py, self, shape)
    }

    /// Return a Host tensor sharing the complete buffer.
    fn to_tensor(&self, shape: Vec<usize>) -> PyResult<PyTensor> {
        self.0
            .to_tensor(shape)
            .map(PyTensor::from)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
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

fn device_name(device: &Device) -> String {
    match *device {
        Device::Host => "host".to_owned(),
        Device::Cpu => "cpu".to_owned(),
        Device::Cuda(i) => format!("cuda:{i}"),
    }
}

pub(crate) fn transfer_error(error: Error) -> PyErr {
    match error {
        Error::UnexpectedDType { .. } | Error::UnsupportedDTypeForOp { .. } => {
            PyValueError::new_err(error.to_string())
        }
        _ => to_py_err(error),
    }
}

pub(crate) fn device_from_name(name: &str) -> PyResult<Device> {
    match name {
        "host" => Ok(Device::Host),
        "cpu" => Ok(Device::Cpu),
        s if s.starts_with("cuda:") => s[5..]
            .parse::<usize>()
            .map(Device::Cuda)
            .map_err(|_| PyValueError::new_err("invalid CUDA device index")),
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

// Keep the Python conversion identical for ranges, fills and arithmetic.
trait ScalarArgument: RangeElement {
    fn read(obj: &Bound<'_, PyAny>) -> PyResult<Self>;
}

macro_rules! scalar_arguments {
    ($($ty:ty),*) => {$(
        impl ScalarArgument for $ty {
            fn read(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
                obj.extract::<Self>()
            }
        }
    )*};
}
scalar_arguments!(u8, u32, i16, i32, i64, f32, f64);

impl ScalarArgument for half::f16 {
    fn read(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_f64(obj.extract()?))
    }
}
impl ScalarArgument for half::bf16 {
    fn read(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_f64(obj.extract()?))
    }
}

// Keep large integer arguments in the integer domain. A second scalar
// (e.g. a clamp bound) uses the same type without another dispatch.
macro_rules! with_scalar {
    ($dtype:expr, $object:expr, $( $second:ident, )? |$value:ident $(, $other:ident)?| $body:expr) => {{
        macro_rules! typed {
            ($ty:ty) => {{
                let $value = <$ty as ScalarArgument>::read($object)?;
                $(let $other = <$ty as ScalarArgument>::read($second)?;)?
                $body
            }};
        }
        match $dtype {
            DType::U8 => typed!(u8),
            DType::U32 => typed!(u32),
            DType::I16 => typed!(i16),
            DType::I32 => typed!(i32),
            DType::I64 => typed!(i64),
            DType::BF16 => typed!(half::bf16),
            DType::F16 => typed!(half::f16),
            DType::F32 => typed!(f32),
            DType::F64 => typed!(f64),
        }
    }};
}

fn input_error(error: Error) -> PyErr {
    match error {
        Error::RoundingOverflow { .. } => PyOverflowError::new_err(error.to_string()),
        Error::InvalidArgument { .. }
        | Error::KernelArgument(_)
        | Error::InvalidTopK { .. }
        | Error::InvalidQuantile { .. }
        | Error::InvalidIndexing { .. }
        | Error::InvalidTolerance
        | Error::InvalidClassCount { .. }
        | Error::InvalidClassIndex { .. }
        | Error::InvalidDecimals { .. }
        | Error::InvalidAxis { .. }
        | Error::DuplicateAxis { .. }
        | Error::InvalidPaddingRank { .. }
        | Error::InvalidPadding { .. }
        | Error::InvalidBroadcast { .. }
        | Error::UnexpectedDType { .. }
        | Error::EmptyTensorForOp { .. }
        | Error::InvalidDim { .. }
        | Error::UnknownOpId(_) => PyValueError::new_err(error.to_string()),
        _ => shape_error(error),
    }
}

fn axis(tensor: &Tensor, dim: isize) -> PyResult<usize> {
    tensor.normalize_axis(dim).map_err(input_error)
}

pub(crate) mod ad;
mod advanced;
mod basic;
pub(crate) mod buffer;
mod contractions;
pub(crate) mod control;
mod counts;
mod elementwise;
mod exclusive;
mod image;
pub(crate) mod ir;
mod parameters;
mod tree;
pub(crate) mod vmap;
pub(crate) use crate::tensor::exclusive::PyExclusiveTensor;
mod factories;
mod inference;
mod io;
mod linear;
mod masks;
mod numerics;
mod ordering;
mod primitive;
mod transform;
pub(crate) use crate::tensor::transform::{PyTransformContext, PyTransformFrame};
mod quantization;
mod reductions;
mod registry;
pub(crate) use crate::tensor::primitive::PyPrimitive;
mod sampling;
mod sequence;
mod spatial;
mod spectral;

#[pymethods]
impl PyTensor {
    /// Create a tensor from array-like values or an existing Rivet Tensor.
    #[new]
    #[pyo3(signature = (data, *, dtype=None, device=None))]
    fn new(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        dtype: Option<&str>,
        device: Option<&str>,
    ) -> PyResult<Self> {
        let target = device.map(device_from_name).transpose()?;
        if let Ok(tensor) = data.extract::<PyRef<'_, PyTensor>>() {
            let source = tensor.inner.clone();
            let dtype = dtype.map(dtype_from_name).transpose()?;
            return py
                .detach(move || {
                    let target = target.as_ref().unwrap_or(source.device());
                    // Convert on the CPU side when crossing the device boundary.
                    if target.is_host_accessible() {
                        let host = source.to_device(target)?;
                        return host.to_dtype(dtype.unwrap_or(host.dtype()));
                    }
                    source
                        .to_dtype(dtype.unwrap_or(source.dtype()))?
                        .to_device(target)
                })
                .map(Self::from)
                .map_err(transfer_error);
        }
        let kwargs = PyDict::new(py);
        let dtype = dtype.map(dtype_from_name).transpose()?;
        // NumPy may lack a BF16 provider. In that case import through F32
        // and let the Rust cast perform the final rounding.
        let cast_bf16 =
            dtype == Some(DType::BF16) && numpy::PyArrayDescr::new(py, "bfloat16").is_err();
        if let Some(dtype) = dtype {
            kwargs.set_item("dtype", if cast_bf16 { "float32" } else { dtype.name() })?;
        }
        let array = py
            .import("numpy")?
            .getattr("asarray")?
            .call((data,), Some(&kwargs))?;
        let mut tensor = Self::from_numpy(&array, device.unwrap_or("cpu"))?;
        if cast_bf16 {
            tensor = tensor.astype(py, "bfloat16")?;
        }
        Ok(tensor)
    }

    /// Copy a NumPy array to the requested device.
    #[staticmethod]
    #[pyo3(signature=(array, *, device="cpu"))]
    fn from_numpy(array: &Bound<'_, PyAny>, device: &str) -> PyResult<Self> {
        crate::numpy::tensor_from_numpy_on(array, device_from_name(device)?).map(Self::from)
    }

    #[staticmethod]
    #[pyo3(signature = (shape, *, dtype="float32", device="cpu"))]
    fn zeros(py: Python<'_>, shape: Vec<usize>, dtype: &str, device: &str) -> PyResult<Self> {
        let device = device_from_name(device)?;
        let dtype = dtype_from_name(dtype)?;
        py.detach(move || Tensor::zeros(shape, dtype, &device))
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[staticmethod]
    #[pyo3(signature = (shape, *, dtype="float32", device="cpu"))]
    fn ones(py: Python<'_>, shape: Vec<usize>, dtype: &str, device: &str) -> PyResult<Self> {
        let device = device_from_name(device)?;
        let dtype = dtype_from_name(dtype)?;
        py.detach(move || Tensor::ones(shape, dtype, &device))
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.dims().iter().copied())
    }

    #[getter]
    fn storage_layout(&self) -> PyResult<&'static str> {
        Ok(self.inner.storage_layout().map_err(input_error)?.name())
    }
    fn supports_exclusive(&self) -> bool {
        self.inner.supports_exclusive()
    }
    fn is_provably_non_overlapping(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .layout()
            .map_err(input_error)?
            .is_provably_non_overlapping())
    }

    /// Logical strides in elements.
    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.inner.stride().map_err(input_error)?.iter().copied(),
        )
    }

    /// Offset of this view from the start of storage, in elements.
    #[getter]
    fn storage_offset(&self) -> PyResult<usize> {
        Ok(self.inner.layout().map_err(input_error)?.start_offset())
    }

    /// Inclusive element offsets touched by this view, or None for an empty view.
    fn storage_bounds(&self) -> PyResult<Option<(usize, usize)>> {
        Ok(self.inner.layout().map_err(input_error)?.storage_bounds())
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }

    #[getter]
    fn device(&self) -> String {
        device_name(self.inner.device())
    }

    #[getter]
    fn device_index(&self) -> Option<usize> {
        match self.inner.device().to_owned() {
            Device::Host | Device::Cpu => None,
            Device::Cuda(i) => Some(i),
        }
    }

    #[getter]
    fn is_host_accessible(&self) -> bool {
        self.inner.device().is_host_accessible()
    }
    fn same_device(&self, other: &Self) -> bool {
        self.inner.device().same_device(other.inner.device())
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
        if let Some(frame) = self.inner.trace_frame() {
            return format!(
                "Tracer(id={}, kind={:?}, shape={:?}, dtype='{}', device='{}')",
                frame.id.get(),
                frame.kind,
                self.inner.dims(),
                self.dtype(),
                self.device()
            );
        }
        format!(
            "Tensor(shape={:?}, dtype='{}', device='{}')",
            self.inner.dims(),
            self.dtype(),
            self.device()
        )
    }

    /// Check that this view fits a storage of storage_len elements, including its offset.
    fn validate_for_storage(&self, storage_len: usize) -> PyResult<()> {
        self.inner
            .layout()
            .map_err(input_error)?
            .validate_for_storage(storage_len)
            .map_err(|err| PyValueError::new_err(err.to_string()))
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

    fn normalize_axis(&self, dim: isize) -> PyResult<usize> {
        axis(&self.inner, dim)
    }

    fn normalize_insert_axis(&self, dim: isize) -> PyResult<usize> {
        self.inner.normalize_insert_axis(dim).map_err(input_error)
    }

    fn normalize_axes(&self, dims: Vec<isize>) -> PyResult<Vec<usize>> {
        self.inner.normalize_axes(&dims).map_err(input_error)
    }

    fn transpose(&self, dim0: isize, dim1: isize) -> PyResult<Self> {
        let dim0 = axis(&self.inner, dim0)?;
        let dim1 = axis(&self.inner, dim1)?;
        self.inner
            .transpose(dim0, dim1)
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn permute(&self, axes: Vec<isize>) -> PyResult<Self> {
        let axes = self.inner.normalize_axes(&axes).map_err(input_error)?;
        self.inner.permute(&axes).map(Self::from).map_err(to_py_err)
    }

    fn narrow(&self, dim: isize, start: usize, length: usize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        self.inner
            .narrow(dim, start, length)
            .map(Self::from)
            .map_err(to_py_err)
    }

    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Self> {
        if index.is_instance_of::<Self>()
            || index
                .cast::<PyTuple>()
                .is_ok_and(|keys| keys.iter().any(|k| k.is_instance_of::<Self>()))
        {
            return advanced::getitem(&self.inner, index);
        }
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
    fn index_select(&self, py: Python<'_>, indexes: &Self, dim: isize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.index_select(&indexes.inner, dim))
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Select an index on one dimension, returning a view without that dimension.
    fn get_on_dim(&self, dim: isize, index: usize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        self.inner
            .get_on_dim(dim, index)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Return a sliding-window view with the window size as the last dimension.
    fn unfold(&self, dim: isize, size: usize, step: usize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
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
        dim: isize,
        left: usize,
        right: usize,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.pad_with_zeros(dim, left, right))
            .map(Self::from)
            .map_err(input_error)
    }

    fn pad_with_same(
        &self,
        py: Python<'_>,
        dim: isize,
        left: usize,
        right: usize,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.pad_with_same(dim, left, right))
            .map(Self::from)
            .map_err(input_error)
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

    /// Shift along one or several dimensions with wraparound.
    fn roll(&self, shift: &Bound<'_, PyAny>, dim: &Bound<'_, PyAny>) -> PyResult<Self> {
        advanced::roll(&self.inner, shift, dim)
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

    /// Share a complete Host allocation or CPU import, or pack the logical values on the host.
    fn host_buffer(&self, py: Python<'_>) -> PyResult<PyHostBuffer> {
        py.detach(|| self.inner.host_buffer())
            .map(PyHostBuffer)
            .map_err(transfer_error)
    }

    /// Return a tensor on the requested device.
    fn to_device(&self, py: Python<'_>, device: &str) -> PyResult<Self> {
        let device = device_from_name(device)?;
        py.detach(|| self.inner.to_device(&device))
            .map(Self::from)
            .map_err(transfer_error)
    }

    /// Copy each input synchronously and return independent tensors in order.
    #[staticmethod]
    #[pyo3(signature=(tensors,device="cpu"))]
    fn copy_many_to(
        py: Python<'_>,
        tensors: Vec<PyRef<'_, Self>>,
        device: &str,
    ) -> PyResult<Vec<Self>> {
        let device = device_from_name(device)?;
        let tensors = tensors.iter().map(|t| t.inner.clone()).collect::<Vec<_>>();
        let copied = py
            .detach(|| Tensor::copy_many_to(&tensors, &device))
            .map_err(input_error)?;
        Ok(copied.into_iter().map(Self::from).collect())
    }

    /// Materialize logical values into new contiguous storage on the target device.
    fn copy_to(&self, py: Python<'_>, device: &str) -> PyResult<Self> {
        let device = device_from_name(device)?;
        py.detach(|| self.inner.copy_to(&device))
            .map(Self::from)
            .map_err(transfer_error)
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
    fn stack(py: Python<'_>, tensors: Vec<PyRef<'_, Self>>, dim: isize) -> PyResult<Self> {
        let dim = tensors
            .first()
            .ok_or_else(|| to_py_err(Error::EmptyTensorList))?
            .inner
            .normalize_insert_axis(dim)
            .map_err(to_py_err)?;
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
    fn cat(py: Python<'_>, tensors: Vec<PyRef<'_, Self>>, dim: isize) -> PyResult<Self> {
        let dim = tensors
            .first()
            .ok_or_else(|| to_py_err(Error::EmptyTensorList))?
            .inner
            .normalize_axis(dim)
            .map_err(to_py_err)?;
        let values: Vec<_> = tensors
            .into_iter()
            .map(|tensor| tensor.inner.clone())
            .collect();
        py.detach(move || Tensor::cat(&values.iter().collect::<Vec<_>>(), dim))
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

    #[pyo3(signature = (dim, *, keepdim=false))]
    fn argmin(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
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
    fn argmax(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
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

    fn __dlpack_device__(&self) -> PyResult<(i32, i32)> {
        if !self.inner.device().is_host_accessible() {
            return Err(PyValueError::new_err(
                "DLPack export requires host-accessible CPU storage. Call cpu() first.",
            ));
        }
        Ok((crate::dlpack::DL_DEVICE_CPU, 0))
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
