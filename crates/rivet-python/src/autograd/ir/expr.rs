//! Python expressions bind whole-array operations to a Rust trace.
#[path = "primitive.rs"]
mod primitive;
pub(crate) use primitive::PyPrimitive;

use crate::tensor::spatial::{Pair, parse_layout};
use crate::tensor::{PyTensor, device_from_name, dtype_from_name};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    pyclass::CompareOp,
    types::{PyList, PyTuple},
};
use rivet_core::{
    Error,
    autograd::{Expr, TensorSpec},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensorSpec>()?;
    m.add_class::<PyExpr>()?;
    m.add_class::<PyPrimitive>()
}

fn invalid(error: Error) -> PyErr {
    match error {
        Error::Autograd(_) | Error::Callback(_) => crate::error::to_py_err(error),
        _ => PyValueError::new_err(error.to_string()),
    }
}

fn dynamic() -> PyErr {
    PyTypeError::new_err(
        "a dynamic traced value cannot be read as Python data, an index or a branch condition",
    )
}

fn operands<'py>(args: &Bound<'py, PyTuple>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if args.len() == 1 {
        let item = args.get_item(0)?;
        if let Ok(items) = item.cast::<PyTuple>() {
            return Ok(items.iter().collect());
        }
        if let Ok(items) = item.cast::<PyList>() {
            return Ok(items.iter().collect());
        }
    }
    Ok(args.iter().collect())
}

/// Shape, element type and device without array storage.
#[pyclass(name = "TensorSpec", module = "rivet.autograd", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PyTensorSpec {
    pub(crate) inner: TensorSpec,
}

#[pymethods]
impl PyTensorSpec {
    #[new]
    #[pyo3(signature = (shape, dtype="float64", device="cpu"))]
    fn new(shape: Vec<usize>, dtype: &str, device: &str) -> PyResult<Self> {
        let inner = TensorSpec::new(shape, dtype_from_name(dtype)?, device_from_name(device)?)
            .map_err(invalid)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn of(tensor: &PyTensor) -> Self {
        Self {
            inner: TensorSpec::of(&tensor.inner),
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "TensorSpec(shape={}, dtype='{}', device='{}')",
            self.shape(py)?.repr()?,
            self.dtype(),
            self.device()
        ))
    }
}

/// A symbolic array belonging to one IR trace.
#[pyclass(name = "Expr", module = "rivet.autograd", frozen)]
pub(crate) struct PyExpr {
    pub(crate) inner: Expr,
}

impl PyTensorSpec {
    fn metadata(&self) -> &TensorSpec {
        &self.inner
    }
}

impl PyExpr {
    fn metadata(&self) -> &TensorSpec {
        self.inner.spec()
    }

    fn wrap(result: rivet_core::Result<Expr>) -> PyResult<Self> {
        result.map(|inner| Self { inner }).map_err(invalid)
    }

    // A tensor capture and a literal have distinct storage precision rules.
    fn operand(&self, value: &Bound<'_, PyAny>) -> PyResult<Expr> {
        if let Ok(expr) = value.cast::<Self>() {
            Ok(expr.get().inner.clone())
        } else if let Ok(tensor) = value.cast::<PyTensor>() {
            self.inner.constant(&tensor.get().inner).map_err(invalid)
        } else if self.inner.spec().dtype.is_int()
            && value.is_exact_instance_of::<pyo3::types::PyInt>()
        {
            self.inner
                .integer(value.extract::<i64>()?, self.inner.spec().dtype)
                .map_err(invalid)
        } else {
            self.inner.scalar(value.extract::<f64>()?).map_err(invalid)
        }
    }

    fn axis(&self, dim: isize) -> PyResult<usize> {
        let rank = self.ndim();
        if dim < 0 {
            rank.checked_sub(dim.unsigned_abs())
        } else {
            let n = dim as usize;
            (n < rank).then_some(n)
        }
        .ok_or_else(|| invalid(Error::InvalidAxis { axis: dim, rank }))
    }

    fn axes(&self, dim: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<usize>> {
        let Some(dim) = dim else {
            return Ok((0..self.ndim()).collect());
        };
        if let Ok(axis) = dim.extract::<isize>() {
            return Ok(vec![self.axis(axis)?]);
        }
        dim.extract::<Vec<isize>>()?
            .into_iter()
            .map(|i| self.axis(i))
            .collect()
    }
}

macro_rules! metadata {
    ($class:ident) => {
        #[pymethods]
        impl $class {
            #[getter]
            fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, self.metadata().shape.dims().iter().copied())
            }
            #[getter]
            fn ndim(&self) -> usize {
                self.metadata().shape.rank()
            }
            #[getter]
            fn size(&self) -> usize {
                self.metadata().shape.elem_count()
            }
            #[getter]
            fn dtype(&self) -> &'static str {
                self.metadata().dtype.name()
            }
            #[getter]
            fn device(&self) -> String {
                self.metadata().device.to_string()
            }
        }
    };
}

metadata!(PyTensorSpec);
metadata!(PyExpr);

macro_rules! unary {
    ($($name:ident),*) => {
        #[pymethods]
        impl PyExpr {
            $(fn $name(&self) -> PyResult<Self> { Self::wrap(self.inner.$name()) })*
        }
    };
}

unary!(
    neg,
    sin,
    cos,
    exp,
    log,
    sqrt,
    tanh,
    sigmoid,
    erf,
    erfc,
    erfinv,
    gamma,
    lgamma,
    digamma,
    log_ndtr,
    square,
    stop_gradient,
    sum_all,
    mean_all
);

#[pymethods]
impl PyExpr {
    fn add(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.add(&self.operand(rhs)?))
    }

    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.add(rhs)
    }

    fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.operand(lhs)?.add(&self.inner))
    }

    fn sub(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.sub(&self.operand(rhs)?))
    }

    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.sub(rhs)
    }

    fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.operand(lhs)?.sub(&self.inner))
    }

    fn mul(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.mul(&self.operand(rhs)?))
    }

    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.mul(rhs)
    }

    fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.operand(lhs)?.mul(&self.inner))
    }

    fn div(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.div(&self.operand(rhs)?))
    }

    fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.div(rhs)
    }

    fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.operand(lhs)?.div(&self.inner))
    }

    fn matmul(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.matmul(&self.operand(rhs)?))
    }

    fn __matmul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.matmul(rhs)
    }

    fn __rmatmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.operand(lhs)?.matmul(&self.inner))
    }

    #[getter]
    fn id(&self) -> usize {
        self.inner.id()
    }

    #[getter]
    fn spec(&self) -> PyTensorSpec {
        PyTensorSpec {
            inner: self.metadata().clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Expr(id={}, shape={:?}, dtype='{}')",
            self.id(),
            self.metadata().shape.dims(),
            self.dtype()
        )
    }

    /// Bind a primitive to explicit operands in this trace.
    #[pyo3(signature=(primitive, *args))]
    fn bind(&self, primitive: &PyPrimitive, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let args = operands(args)?;
        let values = args
            .iter()
            .map(|a| self.operand(a))
            .collect::<PyResult<Vec<_>>>()?;
        Self::wrap(
            self.inner
                .bind(primitive.inner.clone(), &values.iter().collect::<Vec<_>>()),
        )
    }

    fn scalar(&self, value: f64) -> PyResult<Self> {
        Self::wrap(self.inner.scalar(value))
    }

    fn constant(&self, value: &PyTensor) -> PyResult<Self> {
        Self::wrap(self.inner.constant(&value.inner))
    }

    fn detach(&self) -> PyResult<Self> {
        self.stop_gradient()
    }

    fn __neg__(&self) -> PyResult<Self> {
        self.neg()
    }

    /// Trace a uniform draw with this expression's shape and dtype.
    fn random_uniform(&self, key: &crate::random::PyRandomKey) -> PyResult<Self> {
        Self::wrap(self.inner.random_uniform(key.0))
    }

    /// Trace a standard normal draw with this expression's shape and dtype.
    fn random_normal(&self, key: &crate::random::PyRandomKey) -> PyResult<Self> {
        Self::wrap(self.inner.random_normal(key.0))
    }

    fn astype(&self, dtype: &str) -> PyResult<Self> {
        Self::wrap(self.inner.to_dtype(dtype_from_name(dtype)?))
    }

    fn beta(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.beta(&self.operand(other)?))
    }
    fn betainc(&self, a: f64, b: f64) -> PyResult<Self> {
        Self::wrap(self.inner.betainc(a, b))
    }
    fn bessel_jn(&self, order: u16) -> PyResult<Self> {
        Self::wrap(self.inner.bessel_jn(order))
    }
    fn bessel_yn(&self, order: u16) -> PyResult<Self> {
        Self::wrap(self.inner.bessel_yn(order))
    }
    fn zeta(&self, s: f64) -> PyResult<Self> {
        Self::wrap(self.inner.zeta(s))
    }

    fn polygamma(&self, order: u32) -> PyResult<Self> {
        Self::wrap(self.inner.polygamma(order))
    }

    fn powf(&self, exponent: f64) -> PyResult<Self> {
        Self::wrap(self.inner.powf(exponent))
    }

    fn atan2(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.atan2(&self.operand(other)?))
    }

    fn hypot(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.hypot(&self.operand(other)?))
    }

    fn atan2_scalar(&self, value: f64) -> PyResult<Self> {
        Self::wrap(self.inner.atan2_scalar(value))
    }

    fn hypot_scalar(&self, value: f64) -> PyResult<Self> {
        Self::wrap(self.inner.hypot_scalar(value))
    }

    fn pow(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        if rhs.is_instance_of::<Self>() || rhs.is_instance_of::<PyTensor>() {
            Self::wrap(self.inner.pow(&self.operand(rhs)?))
        } else {
            self.powf(rhs.extract()?)
        }
    }

    fn __pow__(&self, rhs: &Bound<'_, PyAny>, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err("modular powers are unsupported"));
        }
        self.pow(rhs)
    }

    fn __rpow__(
        &self,
        lhs: &Bound<'_, PyAny>,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err("modular powers are unsupported"));
        }
        Self::wrap(self.operand(lhs)?.pow(&self.inner))
    }

    #[pyo3(signature=(dim=None, *, keepdim=false))]
    fn sum(&self, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.sum(&self.axes(dim)?, keepdim))
    }

    #[pyo3(signature=(dim=None, *, keepdim=false))]
    fn mean(&self, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.mean(&self.axes(dim)?, keepdim))
    }

    fn reshape(&self, shape: Vec<i128>) -> PyResult<Self> {
        Self::wrap(self.inner.reshape_infer(&shape))
    }

    fn reshape_infer(&self, shape: Vec<i128>) -> PyResult<Self> {
        self.reshape(shape)
    }

    fn broadcast_as(&self, shape: Vec<usize>) -> PyResult<Self> {
        Self::wrap(self.inner.broadcast_as(shape))
    }

    fn broadcast_to(&self, shape: Vec<usize>) -> PyResult<Self> {
        self.broadcast_as(shape)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(weight,bias=None,*,stride=Pair::One(1),padding=Pair::One(0),dilation=Pair::One(1),groups=1,layout="nchw"))]
    fn conv2d(
        &self,
        weight: &Bound<'_, PyAny>,
        bias: Option<&Bound<'_, PyAny>>,
        stride: Pair,
        padding: Pair,
        dilation: Pair,
        groups: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let options = rivet_core::ConvOptions {
            stride: stride.values(),
            padding: padding.values(),
            dilation: dilation.values(),
            groups,
            layout: parse_layout(layout, false)?,
            ..Default::default()
        };
        let weight = self.operand(weight)?;
        let bias = bias.map(|b| self.operand(b)).transpose()?;
        Self::wrap(self.inner.conv2d(&weight, bias.as_ref(), options))
    }

    fn index_select(&self, indexes: &PyTensor, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.index_select(&indexes.inner, self.axis(dim)?))
    }

    fn gather(&self, indexes: &PyTensor, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.gather(&indexes.inner, self.axis(dim)?))
    }

    fn index_add(
        &self,
        indexes: &PyTensor,
        source: &Bound<'_, PyAny>,
        dim: isize,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .index_add(&indexes.inner, &self.operand(source)?, self.axis(dim)?),
        )
    }

    fn scatter_add(
        &self,
        indexes: &PyTensor,
        source: &Bound<'_, PyAny>,
        dim: isize,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .scatter_add(&indexes.inner, &self.operand(source)?, self.axis(dim)?),
        )
    }

    fn permute(&self, axes: Vec<isize>) -> PyResult<Self> {
        let order = axes
            .into_iter()
            .map(|i| self.axis(i))
            .collect::<PyResult<Vec<_>>>()?;
        Self::wrap(self.inner.permute(&order))
    }

    fn transpose(&self, dim0: isize, dim1: isize) -> PyResult<Self> {
        let mut order = (0..self.ndim()).collect::<Vec<_>>();
        order.swap(self.axis(dim0)?, self.axis(dim1)?);
        Self::wrap(self.inner.permute(&order))
    }

    fn t(&self) -> PyResult<Self> {
        self.transpose(-2, -1)
    }

    #[getter(T)]
    fn reversed_axes(&self) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .permute(&(0..self.ndim()).rev().collect::<Vec<_>>()),
        )
    }

    fn weighted_squared_error(
        &self,
        target: &Bound<'_, PyAny>,
        weight: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .weighted_squared_error(&self.operand(target)?, &self.operand(weight)?),
        )
    }

    fn lt(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.lt(&self.operand(rhs)?))
    }
    fn lt_scalar(&self, rhs: f64) -> PyResult<Self> {
        Self::wrap(self.inner.lt_scalar(rhs))
    }
    fn __bool__(&self) -> PyResult<bool> {
        Err(dynamic())
    }
    fn __richcmp__(&self, _other: &Bound<'_, PyAny>, _op: CompareOp) -> PyResult<bool> {
        Err(dynamic())
    }
    fn __index__(&self) -> PyResult<isize> {
        Err(dynamic())
    }
    fn __int__(&self) -> PyResult<i64> {
        Err(dynamic())
    }
    fn __float__(&self) -> PyResult<f64> {
        Err(dynamic())
    }
    fn item(&self) -> PyResult<()> {
        Err(dynamic())
    }
    fn numpy(&self) -> PyResult<()> {
        Err(dynamic())
    }

    #[pyo3(signature=(dtype=None, copy=None))]
    fn __array__(&self, dtype: Option<&Bound<'_, PyAny>>, copy: Option<bool>) -> PyResult<()> {
        let _ = (dtype, copy);
        Err(dynamic())
    }
}
