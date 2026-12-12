use super::*;

fn numeric_error(error: Error) -> PyErr {
    match error {
        Error::InvalidIntegerOperand { .. } | Error::DTypeMismatch { .. } => {
            PyValueError::new_err(error.to_string())
        }
        Error::DivisionByZero { .. } => {
            pyo3::exceptions::PyZeroDivisionError::new_err(error.to_string())
        }
        _ => input_error(error),
    }
}

macro_rules! unary {
    ($($name:ident),+ $(,)?) => {
        #[pymethods]
        impl PyTensor {
            $(
                fn $name(&self, py: Python<'_>) -> PyResult<Self> {
                    py.detach(|| self.inner.$name()).map(Self::from).map_err(numeric_error)
                }
            )+
        }
    };
}

unary! {
    sigmoid, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh,
    erf, erfc, erfinv, gamma, lgamma, digamma, log_ndtr, deg2rad, rad2deg, relu, silu, gelu, gelu_erf, softplus, bitwise_not,
}

#[pymethods]
impl PyTensor {
    fn beta(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.beta(&other.inner))
            .map(Self::from)
            .map_err(numeric_error)
    }
    fn betainc(&self, py: Python<'_>, a: f64, b: f64) -> PyResult<Self> {
        py.detach(|| self.inner.betainc(a, b))
            .map(Self::from)
            .map_err(numeric_error)
    }
    fn bessel_jn(&self, py: Python<'_>, order: u16) -> PyResult<Self> {
        py.detach(|| self.inner.bessel_jn(order))
            .map(Self::from)
            .map_err(numeric_error)
    }
    fn bessel_yn(&self, py: Python<'_>, order: u16) -> PyResult<Self> {
        py.detach(|| self.inner.bessel_yn(order))
            .map(Self::from)
            .map_err(numeric_error)
    }
    fn zeta(&self, py: Python<'_>, s: f64) -> PyResult<Self> {
        py.detach(|| self.inner.zeta(s))
            .map(Self::from)
            .map_err(numeric_error)
    }

    fn polygamma(&self, py: Python<'_>, order: u32) -> PyResult<Self> {
        py.detach(|| self.inner.polygamma(order))
            .map(Self::from)
            .map_err(numeric_error)
    }
}

macro_rules! pair {
    ($($name:ident, $scalar:ident );+ $(;)?) => {
        #[pymethods]
        impl PyTensor {
            $(
                fn $name(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
                    if let Ok(tensor) = other.cast::<Self>() {
                        let rhs = &tensor.get().inner;
                        other.py().detach(|| self.inner.$name(rhs)).map(Self::from).map_err(numeric_error)
                    } else {
                        self.$scalar(other)
                    }
                }
                fn $scalar(&self, value: &Bound<'_, PyAny>) -> PyResult<Self> {
                    with_scalar!(self.inner.dtype(), value, |v| value.py()
                        .detach(|| self.inner.$scalar(v)))
                    .map(Self::from).map_err(numeric_error)
                }
            )+
        }
    };
}

pair! {
    atan2, atan2_scalar;
    hypot, hypot_scalar;
    remainder, remainder_scalar;
    fmod, fmod_scalar;
    floor_divide, floor_divide_scalar;
    bitwise_and, bitwise_and_scalar;
    bitwise_or, bitwise_or_scalar;
    bitwise_xor, bitwise_xor_scalar;
    bitwise_left_shift, bitwise_left_shift_scalar;
    bitwise_right_shift, bitwise_right_shift_scalar;
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(dim=-1))]
    fn softmax(&self, py: Python<'_>, dim: isize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.softmax(dim))
            .map(Self::from)
            .map_err(numeric_error)
    }

    #[pyo3(signature=(dim=-1))]
    fn log_softmax(&self, py: Python<'_>, dim: isize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.log_softmax(dim))
            .map(Self::from)
            .map_err(numeric_error)
    }

    #[pyo3(signature=(mask, dim=-1))]
    fn masked_softmax(&self, py: Python<'_>, mask: &Self, dim: isize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.masked_softmax(&mask.inner, dim))
            .map(Self::from)
            .map_err(numeric_error)
    }

    #[pyo3(signature=(negative_slope=0.01))]
    fn leaky_relu(&self, py: Python<'_>, negative_slope: f64) -> PyResult<Self> {
        py.detach(|| self.inner.leaky_relu(negative_slope))
            .map(Self::from)
            .map_err(numeric_error)
    }

    fn powi(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(tensor) = other.cast::<Self>() {
            let rhs = &tensor.get().inner;
            other
                .py()
                .detach(|| self.inner.powi(rhs))
                .map(Self::from)
                .map_err(numeric_error)
        } else {
            let n = other.extract::<i64>()?;
            other
                .py()
                .detach(|| self.inner.powi(&Tensor::full(n, (), self.inner.device())?))
                .map(Self::from)
                .map_err(numeric_error)
        }
    }

    fn __mod__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.remainder(other)
    }

    fn __floordiv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.floor_divide(other)
    }

    fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.bitwise_and(other)
    }

    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.bitwise_or(other)
    }

    fn __xor__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.bitwise_xor(other)
    }

    fn __lshift__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.bitwise_left_shift(other)
    }

    fn __rshift__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.bitwise_right_shift(other)
    }

    fn __invert__(&self, py: Python<'_>) -> PyResult<Self> {
        self.bitwise_not(py)
    }
}
