use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyTypeError, PyZeroDivisionError},
    pyclass::CompareOp,
};

use rivet_core::CmpOp;

use crate::tensor::*;

fn basic_error(err: Error) -> PyErr {
    match err {
        Error::InvalidIndex { .. } | Error::NegativeIndex { .. } | Error::InvalidNarrow { .. } => {
            PyIndexError::new_err(err.to_string())
        }
        Error::InvalidRank { .. }
        | Error::InvalidRangeStep
        | Error::InvalidChunkCount { .. }
        | Error::ShapeMismatchBinary { .. }
        | Error::MatmulShapeMismatch { .. }
        | Error::DTypeMismatch { .. } => PyValueError::new_err(err.to_string()),
        Error::RangeOverflow => PyOverflowError::new_err(err.to_string()),
        Error::DivisionByZero { .. } => PyZeroDivisionError::new_err(err.to_string()),
        _ => input_error(err),
    }
}

fn range<T: ScalarArgument + rivet_core::TensorElement>(
    py: Python<'_>,
    first: T,
    device: Device,
    end: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let (start, end) = match end {
        Some(stop) => (first, <T as ScalarArgument>::read(stop)?),
        None => (T::zero(), first),
    };
    let step = step
        .map(<T as ScalarArgument>::read)
        .transpose()?
        .unwrap_or_else(T::one);
    py.detach(|| Tensor::arange_step(start, end, step, &device))
        .map(PyTensor::from)
        .map_err(basic_error)
}

impl PyTensor {
    pub(super) fn scalar_tensor<'a>(value: &'a Bound<'_, PyAny>) -> PyResult<Option<&'a Tensor>> {
        let Ok(tensor) = value.cast::<Self>() else {
            return Ok(None);
        };
        let x = &tensor.get().inner;
        if x.rank() != 0 {
            return Err(PyValueError::new_err("expected a rank-zero tensor"));
        }
        Ok(Some(x))
    }

    fn compare_scalar(&self, rhs: &Bound<'_, PyAny>, op: CmpOp) -> PyResult<Self> {
        if let Some(x) = Self::scalar_tensor(rhs)?
            && !x.is_weak_scalar()
        {
            return rhs
                .py()
                .detach(|| {
                    self.inner
                        .cmp(&x.broadcast_as(self.inner.shape().clone())?, op)
                })
                .map(Self::from)
                .map_err(basic_error);
        }
        self.compare(rhs, op)
    }

    fn compare(&self, rhs: &Bound<'_, PyAny>, op: CmpOp) -> PyResult<Self> {
        let py = rhs.py();
        if let Ok(tensor) = rhs.cast::<Self>() {
            let other = &tensor.get().inner;
            py.detach(|| self.inner.cmp(other, op))
        } else {
            with_scalar!(self.inner.dtype(), rhs, |value| py
                .detach(|| self.inner.cmp_scalar(value, op)))
        }
        .map(Self::from)
        .map_err(basic_error)
    }
}

macro_rules! scalar_op {
    ($lhs:expr, $rhs:expr, $method:ident) => {{
        let promoted;
        let x = if $lhs.is_weak_scalar()
            && !$lhs.dtype().is_float()
            && $rhs.is_instance_of::<pyo3::types::PyFloat>()
        {
            promoted = $lhs.promote_weak_float().map_err(basic_error)?;
            &promoted
        } else {
            &$lhs
        };
        with_scalar!(x.dtype(), $rhs, |value| $rhs
            .py()
            .detach(|| x.$method(value)))
        .map(Self::from)
        .map_err(basic_error)
    }};
}

macro_rules! binary_op {
    ($lhs:expr, $rhs:expr, $tensor:ident, $scalar:ident) => {
        if let Ok(tensor) = $rhs.cast::<Self>() {
            let other = &tensor.get().inner;
            $rhs.py()
                .detach(|| $lhs.$tensor(other))
                .map(Self::from)
                .map_err(basic_error)
        } else {
            scalar_op!($lhs, $rhs, $scalar)
        }
    };
}

#[pymethods]
impl PyTensor {
    /// Fill aligned CPU storage. By default use int64 for integers and float32 otherwise.
    #[staticmethod]
    #[pyo3(signature = (shape, value, *, dtype=None, device="cpu"))]
    fn full(
        shape: Vec<usize>,
        value: &Bound<'_, PyAny>,
        dtype: Option<&str>,
        device: &str,
    ) -> PyResult<Self> {
        let device = device_from_name(device)?;
        let dtype = match dtype {
            Some(name) => dtype_from_name(name)?,
            None if value.hasattr("__index__")? => DType::I64,
            None => DType::F32,
        };
        with_scalar!(dtype, value, |fill| value
            .py()
            .detach(|| Tensor::full(fill, shape, &device)))
        .map(Self::from)
        .map_err(basic_error)
    }

    fn zeros_like(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.zeros_like())
            .map(Self::from)
            .map_err(basic_error)
    }

    fn ones_like(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.ones_like())
            .map(Self::from)
            .map_err(basic_error)
    }

    /// Half-open range. A single positional argument specifies the exclusive end.
    #[staticmethod]
    #[pyo3(signature = (start, end=None, step=None, *, dtype=None, device="cpu"))]
    fn arange(
        start: &Bound<'_, PyAny>,
        end: Option<&Bound<'_, PyAny>>,
        step: Option<&Bound<'_, PyAny>>,
        dtype: Option<&str>,
        device: &str,
    ) -> PyResult<Self> {
        let device = device_from_name(device)?;
        let dtype = if let Some(name) = dtype {
            dtype_from_name(name)?
        } else {
            let mut inferred = DType::I64;
            for obj in [Some(start), end, step].into_iter().flatten() {
                if !obj.hasattr("__index__")? {
                    inferred = DType::F32;
                    break;
                }
            }
            inferred
        };
        with_scalar!(dtype, start, |first| range(
            start.py(),
            first,
            device,
            end,
            step
        ))
    }

    /// Return a Python number from a rank-zero tensor.
    fn item(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        macro_rules! scalar {
            ($ty:ty) => {
                self.inner.to_scalar::<$ty>().map_err(basic_error)?
            };
        }
        match self.inner.dtype() {
            DType::U8 => scalar!(u8).into_py_any(py),
            DType::U32 => scalar!(u32).into_py_any(py),
            DType::I16 => scalar!(i16).into_py_any(py),
            DType::I32 => scalar!(i32).into_py_any(py),
            DType::I64 => scalar!(i64).into_py_any(py),
            DType::F16 => scalar!(half::f16).to_f32().into_py_any(py),
            DType::BF16 => scalar!(half::bf16).to_f32().into_py_any(py),
            DType::F32 => scalar!(f32).into_py_any(py),
            DType::F64 => scalar!(f64).into_py_any(py),
        }
    }

    #[pyo3(signature = (dim=None))]
    fn squeeze(&self, dim: Option<isize>) -> PyResult<Self> {
        match dim {
            Some(dim) => self.inner.squeeze(axis(&self.inner, dim)?),
            None => self.inner.squeeze_all(),
        }
        .map(Self::from)
        .map_err(basic_error)
    }

    fn unsqueeze(&self, dim: isize) -> PyResult<Self> {
        let dim = self.inner.normalize_insert_axis(dim).map_err(input_error)?;
        self.inner
            .unsqueeze(dim)
            .map(Self::from)
            .map_err(basic_error)
    }

    #[pyo3(signature = (start_dim=None, end_dim=None))]
    fn flatten(
        &self,
        py: Python<'_>,
        start_dim: Option<isize>,
        end_dim: Option<isize>,
    ) -> PyResult<Self> {
        let start = start_dim.map(|d| axis(&self.inner, d)).transpose()?;
        let end = end_dim.map(|d| axis(&self.inner, d)).transpose()?;
        py.detach(|| match (start, end) {
            (None, None) => self.inner.flatten_all(),
            (Some(a), None) => self.inner.flatten_from(a),
            (None, Some(b)) => self.inner.flatten_to(b),
            (Some(a), Some(b)) => self.inner.flatten(a, b),
        })
        .map(Self::from)
        .map_err(basic_error)
    }

    fn flatten_all(&self, py: Python<'_>) -> PyResult<Self> {
        self.flatten(py, None, None)
    }

    #[pyo3(signature = (chunks, dim=0))]
    fn chunk(&self, py: Python<'_>, chunks: usize, dim: isize) -> PyResult<Vec<Self>> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.chunk(chunks, dim))
            .map(|chunks| chunks.into_iter().map(Self::from).collect())
            .map_err(basic_error)
    }

    fn repeat(&self, py: Python<'_>, repeats: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.inner.repeat(repeats))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn flip(&self, py: Python<'_>, dims: Vec<isize>) -> PyResult<Self> {
        let axes = self.inner.normalize_axes(&dims).map_err(input_error)?;
        py.detach(|| self.inner.flip(&axes))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn t(&self) -> PyResult<Self> {
        self.inner.t().map(Self::from).map_err(basic_error)
    }

    fn neg(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.neg())
            .map(Self::from)
            .map_err(basic_error)
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        self.neg(py)
    }

    fn abs(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.abs())
            .map(Self::from)
            .map_err(basic_error)
    }

    fn __abs__(&self, py: Python<'_>) -> PyResult<Self> {
        self.abs(py)
    }

    fn add(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.add(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn sub(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.sub(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn mul(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.mul(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn div(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.div(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        binary_op!(self.inner, rhs, broadcast_add, add_scalar)
    }
    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        binary_op!(self.inner, rhs, broadcast_sub, sub_scalar)
    }
    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        binary_op!(self.inner, rhs, broadcast_mul, mul_scalar)
    }
    fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        binary_op!(self.inner, rhs, broadcast_div, div_scalar)
    }
    fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.add_scalar(lhs)
    }
    fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.rsub_scalar(lhs)
    }
    fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.mul_scalar(lhs)
    }
    fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.rdiv_scalar(lhs)
    }
    fn add_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::scalar_tensor(rhs)?;
        binary_op!(self.inner, rhs, broadcast_add, add_scalar)
    }
    fn sub_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::scalar_tensor(rhs)?;
        binary_op!(self.inner, rhs, broadcast_sub, sub_scalar)
    }
    fn mul_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::scalar_tensor(rhs)?;
        binary_op!(self.inner, rhs, broadcast_mul, mul_scalar)
    }
    fn div_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::scalar_tensor(rhs)?;
        binary_op!(self.inner, rhs, broadcast_div, div_scalar)
    }
    fn rsub_scalar(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Some(x) = Self::scalar_tensor(lhs)? {
            return lhs
                .py()
                .detach(|| x.broadcast_sub(&self.inner))
                .map(Self::from)
                .map_err(basic_error);
        }
        scalar_op!(self.inner, lhs, rsub_scalar)
    }
    fn rdiv_scalar(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Some(x) = Self::scalar_tensor(lhs)? {
            return lhs
                .py()
                .detach(|| x.broadcast_div(&self.inner))
                .map(Self::from)
                .map_err(basic_error);
        }
        scalar_op!(self.inner, lhs, rdiv_scalar)
    }

    fn affine(
        &self,
        py: Python<'_>,
        mul: &Bound<'_, PyAny>,
        add: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let coeff = |v: &Bound<'_, PyAny>| -> PyResult<Tensor> {
            match Self::scalar_tensor(v)? {
                Some(t) => Ok(t.clone()),
                None => {
                    Tensor::full(v.extract::<f64>()?, (), self.inner.device()).map_err(basic_error)
                }
            }
        };
        if mul.is_instance_of::<Self>() || add.is_instance_of::<Self>() {
            let (a, b) = (coeff(mul)?, coeff(add)?);
            py.detach(|| self.inner.affine_tensor(&a, &b))
        } else {
            let (a, b) = (mul.extract()?, add.extract()?);
            py.detach(|| self.inner.affine(a, b))
        }
        .map(Self::from)
        .map_err(basic_error)
    }
    fn elu(&self, py: Python<'_>, alpha: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Some(value) = Self::scalar_tensor(alpha)? {
            py.detach(|| self.inner.elu_tensor(value))
        } else {
            let value = alpha.extract()?;
            py.detach(|| self.inner.elu(value))
        }
        .map(Self::from)
        .map_err(basic_error)
    }
    fn powf(&self, py: Python<'_>, exponent: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Some(value) = Self::scalar_tensor(exponent)? {
            py.detach(|| self.inner.broadcast_pow(value))
        } else {
            let value = exponent.extract()?;
            py.detach(|| self.inner.powf(value))
        }
        .map(Self::from)
        .map_err(basic_error)
    }
    fn powi_scalar(&self, py: Python<'_>, exponent: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Some(value) = Self::scalar_tensor(exponent)? {
            py.detach(|| self.inner.powi(value))
        } else {
            let value = exponent.extract()?;
            py.detach(|| self.inner.powi_scalar(value))
        }
        .map(Self::from)
        .map_err(basic_error)
    }
    fn pow(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.pow(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }
    fn broadcast_pow(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.broadcast_pow(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }
    fn __pow__(&self, rhs: &Bound<'_, PyAny>, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "modular tensor powers are unsupported",
            ));
        }
        if let Ok(tensor) = rhs.cast::<Self>() {
            self.broadcast_pow(rhs.py(), tensor.get())
        } else if self.inner.dtype().is_int() {
            self.powi_scalar(rhs.py(), rhs)
        } else {
            self.powf(rhs.py(), rhs)
        }
    }
    fn clamp(&self, min: &Bound<'_, PyAny>, max: &Bound<'_, PyAny>) -> PyResult<Self> {
        if min.is_instance_of::<Self>() || max.is_instance_of::<Self>() {
            let bound = |v: &Bound<'_, PyAny>| -> PyResult<Tensor> {
                match Self::scalar_tensor(v)? {
                    Some(t) => Ok(t.clone()),
                    None => with_scalar!(self.inner.dtype(), v, |x| Tensor::full(
                        x,
                        (),
                        self.inner.device()
                    ))
                    .map_err(basic_error),
                }
            };
            let (lo, hi) = (bound(min)?, bound(max)?);
            return min
                .py()
                .detach(|| self.inner.clamp_tensor(&lo, &hi))
                .map(Self::from)
                .map_err(basic_error);
        }
        with_scalar!(self.inner.dtype(), min, max, |lo, hi| min
            .py()
            .detach(|| self.inner.clamp(lo, hi)))
        .map(Self::from)
        .map_err(basic_error)
    }

    #[classattr]
    const __hash__: Option<Py<PyAny>> = None;

    fn __bool__(&self) -> PyResult<bool> {
        self.inner.to_bool().map_err(|_| {
            PyValueError::new_err("tensor truth requires a rank-zero scalar; use any() or all()")
        })
    }

    fn __richcmp__(&self, rhs: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let op = match op {
            CompareOp::Eq => CmpOp::Eq,
            CompareOp::Ne => CmpOp::Ne,
            CompareOp::Lt => CmpOp::Lt,
            CompareOp::Le => CmpOp::Le,
            CompareOp::Gt => CmpOp::Gt,
            CompareOp::Ge => CmpOp::Ge,
        };
        match self.compare(rhs, op) {
            Ok(result) => result.into_py_any(rhs.py()),
            Err(err)
                if err.is_instance_of::<PyTypeError>(rhs.py())
                    && !rhs.hasattr("__float__")?
                    && !rhs.hasattr("__index__")? =>
            {
                Ok(rhs.py().NotImplemented())
            }
            Err(err) => Err(err),
        }
    }

    fn eq(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare(rhs, CmpOp::Eq)
    }
    fn ne(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare(rhs, CmpOp::Ne)
    }
    fn lt(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare(rhs, CmpOp::Lt)
    }
    fn le(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare(rhs, CmpOp::Le)
    }
    fn gt(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare(rhs, CmpOp::Gt)
    }
    fn ge(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare(rhs, CmpOp::Ge)
    }
    fn eq_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare_scalar(rhs, CmpOp::Eq)
    }
    fn ne_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare_scalar(rhs, CmpOp::Ne)
    }
    fn lt_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare_scalar(rhs, CmpOp::Lt)
    }
    fn le_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare_scalar(rhs, CmpOp::Le)
    }
    fn gt_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare_scalar(rhs, CmpOp::Gt)
    }
    fn ge_scalar(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.compare_scalar(rhs, CmpOp::Ge)
    }

    fn where_cond(&self, py: Python<'_>, on_true: &Self, on_false: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.where_cond(&on_true.inner, &on_false.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn dynamic_slice(&self, py: Python<'_>, starts: &Self, sizes: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.inner.dynamic_slice(&starts.inner, &sizes))
            .map(Self::from)
            .map_err(basic_error)
    }
    fn batch_gather(&self, py: Python<'_>, indices: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.batch_gather(&indices.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn gather(&self, py: Python<'_>, indexes: &Self, dim: isize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.gather(&indexes.inner, dim))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn embedding(&self, py: Python<'_>, indexes: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.embedding(&indexes.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn scatter(&self, py: Python<'_>, indexes: &Self, source: &Self, dim: isize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.scatter(&indexes.inner, &source.inner, dim))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn scatter_add(
        &self,
        py: Python<'_>,
        indexes: &Self,
        source: &Self,
        dim: isize,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.scatter_add(&indexes.inner, &source.inner, dim))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn index_add(
        &self,
        py: Python<'_>,
        indexes: &Self,
        source: &Self,
        dim: isize,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.index_add(&indexes.inner, &source.inner, dim))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn slice_scatter(
        &self,
        py: Python<'_>,
        source: &Self,
        dim: isize,
        start: usize,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.slice_scatter(&source.inner, dim, start))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn dot(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.dot(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn norm(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.norm())
            .map(Self::from)
            .map_err(basic_error)
    }

    fn solve(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.solve(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn inv(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.inv())
            .map(Self::from)
            .map_err(basic_error)
    }

    fn det(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.det())
            .map(Self::from)
            .map_err(basic_error)
    }

    fn cholesky(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.cholesky())
            .map(Self::from)
            .map_err(basic_error)
    }

    fn qr(&self, py: Python<'_>) -> PyResult<(Self, Self)> {
        py.detach(|| self.inner.qr())
            .map(|(a, b)| (a.into(), b.into()))
            .map_err(basic_error)
    }

    fn lu(&self, py: Python<'_>) -> PyResult<(Self, Self, Self)> {
        py.detach(|| self.inner.lu())
            .map(|(a, b, c)| (a.into(), b.into(), c.into()))
            .map_err(basic_error)
    }

    fn svd(&self, py: Python<'_>) -> PyResult<(Self, Self, Self)> {
        py.detach(|| self.inner.svd())
            .map(|(a, b, c)| (a.into(), b.into(), c.into()))
            .map_err(basic_error)
    }

    fn eigh(&self, py: Python<'_>) -> PyResult<(Self, Self)> {
        py.detach(|| self.inner.eigh())
            .map(|(a, b)| (a.into(), b.into()))
            .map_err(basic_error)
    }

    fn norm_l1(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.norm_l1())
            .map(Self::from)
            .map_err(basic_error)
    }

    fn mv(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.mv(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }

    fn outer(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.outer(&rhs.inner))
            .map(Self::from)
            .map_err(basic_error)
    }
}
