//! Python storage and conversion boundaries for interleaved complex arrays.
use crate::{
    error::to_py_err,
    numpy::{tensor_from_numpy, tensor_to_numpy},
    tensor::{PyTensor, spectral::parse_norm},
};
use numpy::{Complex32, Complex64, PyArrayDyn, PyArrayMethods};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyComplex, PyComplexMethods, PyDict, PyTuple},
};
use rivet_core::{ComplexDType, ComplexTensor, DType, Device, Error, Tensor};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyComplexTensor>()
}

fn invalid(error: Error) -> PyErr {
    match error {
        Error::Autograd(_) | Error::Callback(_) => to_py_err(error),
        _ => PyValueError::new_err(error.to_string()),
    }
}

fn precision(name: &str) -> PyResult<ComplexDType> {
    match name {
        "complex64" => Ok(ComplexDType::C64),
        "complex128" => Ok(ComplexDType::C128),
        _ => Err(PyValueError::new_err("expected complex64 or complex128")),
    }
}

fn real(value: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    if let Ok(t) = value.cast::<PyTensor>() {
        return Ok(t.get().inner.clone());
    }
    let array = value
        .py()
        .import("numpy")?
        .call_method1("asarray", (value,))?;
    let t = tensor_from_numpy(&array)?;
    if matches!(t.dtype(), DType::F32 | DType::F64) {
        Ok(t)
    } else {
        t.to_dtype(DType::F64).map_err(invalid)
    }
}

fn import(value: &Bound<'_, PyAny>) -> PyResult<ComplexTensor> {
    macro_rules! read {
        ($ty:ty) => {
            if let Ok(a) = value.cast::<PyArrayDyn<$ty>>() {
                let read = a.readonly();
                let v = read.as_array();
                let mut shape = v.shape().to_vec();
                shape.push(2);
                let packed = Tensor::from_exact_writer(shape, &Device::Cpu, |out| {
                    for item in v.iter() {
                        out.write_next(item.re)?;
                        out.write_next(item.im)?;
                    }
                    Ok(())
                })
                .map_err(invalid)?;
                return ComplexTensor::from_packed(packed).map_err(invalid);
            }
        };
    }
    read!(Complex32);
    read!(Complex64);
    Err(PyTypeError::new_err(
        "expected a complex64 or complex128 NumPy array",
    ))
}

#[pyclass(name = "ComplexTensor", module = "rivet", frozen)]
pub(crate) struct PyComplexTensor {
    pub(crate) inner: ComplexTensor,
}
impl From<ComplexTensor> for PyComplexTensor {
    fn from(inner: ComplexTensor) -> Self {
        Self { inner }
    }
}

impl PyComplexTensor {
    fn operand(&self, value: &Bound<'_, PyAny>) -> PyResult<ComplexTensor> {
        if let Ok(z) = value.cast::<Self>() {
            return Ok(z.get().inner.clone());
        }
        if let Ok(t) = value.cast::<PyTensor>() {
            return ComplexTensor::from_real(&t.get().inner).map_err(invalid);
        }
        let (re, im) = if let Ok(z) = value.cast::<PyComplex>() {
            (z.real(), z.imag())
        } else {
            (value.extract::<f64>()?, 0.)
        };
        let scalar = Tensor::from_slice(&[re, im], 2, &Device::Cpu)
            .and_then(|t| t.to_dtype(self.inner.dtype().real_dtype()))
            .map_err(invalid)?;
        ComplexTensor::from_packed(scalar).map_err(invalid)
    }
    fn binary(
        &self,
        other: &Bound<'_, PyAny>,
        reverse: bool,
        op: fn(&ComplexTensor, &ComplexTensor) -> rivet_core::Result<ComplexTensor>,
    ) -> PyResult<Self> {
        let peer = self.operand(other)?;
        let (lhs, rhs) = if reverse {
            (&peer, &self.inner)
        } else {
            (&self.inner, &peer)
        };
        other
            .py()
            .detach(|| op(lhs, rhs))
            .map(Self::from)
            .map_err(invalid)
    }
}

#[pymethods]
impl PyComplexTensor {
    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(rhs, false, ComplexTensor::add)
    }
    fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(lhs, true, ComplexTensor::add)
    }
    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(rhs, false, ComplexTensor::sub)
    }
    fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(lhs, true, ComplexTensor::sub)
    }
    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(rhs, false, ComplexTensor::mul)
    }
    fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(lhs, true, ComplexTensor::mul)
    }
    fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(rhs, false, ComplexTensor::div)
    }
    fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(lhs, true, ComplexTensor::div)
    }
    fn __matmul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(rhs, false, ComplexTensor::matmul)
    }
    fn __rmatmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary(lhs, true, ComplexTensor::matmul)
    }
    #[new]
    #[pyo3(signature=(real,imag=None,*,dtype=None))]
    fn new(
        real: &Bound<'_, PyAny>,
        imag: Option<&Bound<'_, PyAny>>,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let target = dtype.map(precision).transpose()?;
        let result = if let Some(im) = imag {
            ComplexTensor::from_parts(&self::real(real)?, &self::real(im)?).map_err(invalid)?
        } else if let Ok(z) = real.cast::<Self>() {
            z.get().inner.clone()
        } else if let Ok(t) = real.cast::<PyTensor>() {
            ComplexTensor::from_real(&t.get().inner).map_err(invalid)?
        } else {
            let array = real
                .py()
                .import("numpy")?
                .call_method1("asarray", (real,))?;
            if array.is_instance_of::<PyArrayDyn<Complex32>>()
                || array.is_instance_of::<PyArrayDyn<Complex64>>()
            {
                import(&array)?
            } else {
                ComplexTensor::from_real(&self::real(&array)?).map_err(invalid)?
            }
        };
        match target {
            Some(dtype) => result.to_dtype(dtype).map(Self::from).map_err(invalid),
            None => Ok(result.into()),
        }
    }

    #[staticmethod]
    fn from_packed(packed: &PyTensor) -> PyResult<Self> {
        ComplexTensor::from_packed(packed.inner.clone())
            .map(Self::from)
            .map_err(invalid)
    }
    #[staticmethod]
    fn from_parts(real: &PyTensor, imag: &PyTensor) -> PyResult<Self> {
        ComplexTensor::from_parts(&real.inner, &imag.inner)
            .map(Self::from)
            .map_err(invalid)
    }
    #[staticmethod]
    fn from_real(real: &PyTensor) -> PyResult<Self> {
        ComplexTensor::from_real(&real.inner)
            .map(Self::from)
            .map_err(invalid)
    }
    #[staticmethod]
    fn from_numpy(array: &Bound<'_, PyAny>) -> PyResult<Self> {
        import(array).map(Self::from)
    }
    #[getter]
    fn packed(&self) -> PyTensor {
        self.inner.packed().clone().into()
    }
    #[getter]
    fn real(&self) -> PyResult<PyTensor> {
        self.inner.real().map(PyTensor::from).map_err(invalid)
    }
    #[getter]
    fn imag(&self) -> PyResult<PyTensor> {
        self.inner.imag().map(PyTensor::from).map_err(invalid)
    }
    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype().name()
    }
    #[getter]
    fn device(&self) -> &'static str {
        match self.inner.device() {
            Device::Cpu => "cpu",
        }
    }
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.dims())
    }
    #[getter]
    fn size(&self) -> usize {
        self.inner.elem_count()
    }
    #[getter]
    fn ndim(&self) -> usize {
        self.inner.rank()
    }
    #[getter]
    fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }
    fn require_grad(&self) -> PyResult<Self> {
        self.inner.require_grad().map(Self::from).map_err(invalid)
    }
    fn detach(&self) -> Self {
        self.inner.detach().into()
    }
    #[getter]
    fn grad(&self) -> PyResult<Option<Self>> {
        self.inner
            .grad()
            .map(|x| x.map(Self::from))
            .map_err(invalid)
    }
    fn backward(&self, py: Python<'_>, seed: &Self) -> PyResult<()> {
        py.detach(|| self.inner.backward(&seed.inner))
            .map_err(invalid)
    }
    fn zero_grad(&self) -> PyResult<()> {
        self.inner.zero_grad().map_err(invalid)
    }
    fn astype(&self, py: Python<'_>, dtype: &str) -> PyResult<Self> {
        let dtype = precision(dtype)?;
        py.detach(|| self.inner.to_dtype(dtype))
            .map(Self::from)
            .map_err(invalid)
    }
    /// Read-only view of the interleaved storage. Detach tracked arrays first.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let array = tensor_to_numpy(py, self.inner.packed().clone())?;
        Ok(array
            .bind(py)
            .call_method1("view", (self.dtype(),))?
            .call_method1("squeeze", (-1,))?
            .unbind())
    }
    #[pyo3(signature=(dtype=None,copy=None))]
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
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "ComplexTensor(shape={}, dtype='{}', device='{}')",
            self.shape(py)?.repr()?,
            self.dtype(),
            self.device()
        ))
    }
    fn conj(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.conj())
            .map(Self::from)
            .map_err(invalid)
    }
    fn t(&self) -> PyResult<Self> {
        self.inner.t().map(Self::from).map_err(invalid)
    }
    #[getter(T)]
    fn transpose(&self) -> PyResult<Self> {
        self.t()
    }
    #[getter(H)]
    fn adjoint(&self, py: Python<'_>) -> PyResult<Self> {
        self.hermitian(py)
    }
    fn hermitian(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.hermitian())
            .map(Self::from)
            .map_err(invalid)
    }
    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.neg())
            .map(Self::from)
            .map_err(invalid)
    }
    fn matmul(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__matmul__(rhs)
    }
    fn exp(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.exp())
            .map(Self::from)
            .map_err(invalid)
    }
    fn abs(&self, py: Python<'_>) -> PyResult<PyTensor> {
        py.detach(|| self.inner.abs())
            .map(PyTensor::from)
            .map_err(invalid)
    }
    fn __abs__(&self, py: Python<'_>) -> PyResult<PyTensor> {
        self.abs(py)
    }
    fn abs_square(&self, py: Python<'_>) -> PyResult<PyTensor> {
        py.detach(|| self.inner.abs_square())
            .map(PyTensor::from)
            .map_err(invalid)
    }
    #[pyo3(signature=(dim=None,keepdim=false))]
    fn sum(&self, py: Python<'_>, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        let dims = match dim {
            None => (0..self.ndim() as isize).collect::<Vec<_>>(),
            Some(dim) => match dim.extract::<isize>() {
                Ok(axis) => vec![axis],
                Err(_) => dim.extract::<Vec<isize>>()?,
            },
        };
        py.detach(|| self.inner.sum_dims(&dims, keepdim))
            .map(Self::from)
            .map_err(invalid)
    }
    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn fft(&self, py: Python<'_>, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        let norm = parse_norm(norm)?;
        py.detach(|| self.inner.fft(dim, n, norm))
            .map(Self::from)
            .map_err(invalid)
    }
    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn ifft(&self, py: Python<'_>, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        let norm = parse_norm(norm)?;
        py.detach(|| self.inner.ifft(dim, n, norm))
            .map(Self::from)
            .map_err(invalid)
    }
}
