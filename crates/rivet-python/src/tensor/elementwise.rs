use super::*;

macro_rules! unary_methods {
    ($($name:ident),+ $(,)?) => {
        #[pymethods]
        impl PyTensor {
            $(
                fn $name(&self, py: Python<'_>) -> PyResult<Self> {
                    py.detach(|| self.inner.$name()).map(Self::from).map_err(input_error)
                }
            )+
        }
    };
}

unary_methods!(
    exp, log, log1p, expm1, sqrt, square, recip, rsqrt, floor, ceil, round, trunc, sign
);

macro_rules! extremum {
    ($name:ident, $broadcast:ident, $scalar:ident, $clamp:ident, $lower:literal) => {
        #[pymethods]
        impl PyTensor {
            #[pyo3(signature = (other, *, broadcast=true))]
            fn $name(
                &self,
                py: Python<'_>,
                other: &Bound<'_, PyAny>,
                broadcast: bool,
            ) -> PyResult<Self> {
                if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
                    let rhs = &rhs.inner;
                    py.detach(|| {
                        if broadcast {
                            self.inner.$broadcast(rhs)
                        } else {
                            self.inner.$name(rhs)
                        }
                    })
                    .map(Self::from)
                    .map_err(input_error)
                } else {
                    self.$scalar(py, other)
                }
            }

            fn $broadcast(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
                py.detach(|| self.inner.$broadcast(&other.inner))
                    .map(Self::from)
                    .map_err(input_error)
            }

            fn $scalar(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
                with_scalar!(self.inner.dtype(), value, |v| py
                    .detach(|| self.inner.$scalar(v)))
                .map(Self::from)
                .map_err(input_error)
            }

            fn $clamp(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
                if let Ok(t) = value.cast::<Self>() {
                    let other = &t.get().inner;
                    return py
                        .detach(|| {
                            if $lower {
                                self.inner.clamp_tensor(Some(other), None)
                            } else {
                                self.inner.clamp_tensor(None, Some(other))
                            }
                        })
                        .map(Self::from)
                        .map_err(input_error);
                }
                with_scalar!(self.inner.dtype(), value, |v| py
                    .detach(|| self.inner.$clamp(v)))
                .map(Self::from)
                .map_err(input_error)
            }
        }
    };
}

extremum!(minimum, broadcast_minimum, minimum_scalar, clamp_max, false);
extremum!(maximum, broadcast_maximum, maximum_scalar, clamp_min, true);

#[pymethods]
impl PyTensor {
    /// Round to decimal places, resolving ties to the nearest even multiple.
    fn round_to(&self, py: Python<'_>, decimals: i32) -> PyResult<Self> {
        py.detach(|| self.inner.round_to(decimals))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (ndigits=None))]
    fn __round__(&self, py: Python<'_>, ndigits: Option<i32>) -> PyResult<Self> {
        self.round_to(py, ndigits.unwrap_or(0))
    }
}
