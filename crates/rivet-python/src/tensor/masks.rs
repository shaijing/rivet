use super::*;

#[pymethods]
impl PyTensor {
    fn is_nan(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.is_nan())
            .map(Self::from)
            .map_err(input_error)
    }

    fn is_inf(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.is_inf())
            .map(Self::from)
            .map_err(input_error)
    }

    fn is_finite(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.is_finite())
            .map(Self::from)
            .map_err(input_error)
    }

    fn contains_nan(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.inner.contains_nan()).map_err(input_error)
    }

    /// Replace nonfinite values. Only finite inputs pass derivatives through.
    #[pyo3(signature=(nan=0.0,posinf=None,neginf=None))]
    fn nan_to_num(
        &self,
        py: Python<'_>,
        nan: f64,
        posinf: Option<f64>,
        neginf: Option<f64>,
    ) -> PyResult<Self> {
        py.detach(|| self.inner.nan_to_num(nan, posinf, neginf))
            .map(Self::from)
            .map_err(input_error)
    }

    fn logical_not(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.logical_not())
            .map(Self::from)
            .map_err(input_error)
    }

    fn logical_and(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.logical_and(&other.inner))
            .map(Self::from)
            .map_err(input_error)
    }

    fn logical_or(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.logical_or(&other.inner))
            .map(Self::from)
            .map_err(input_error)
    }

    fn logical_xor(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.logical_xor(&other.inner))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=None, *,keepdim=false))]
    fn any(&self, py: Python<'_>, dim: Option<isize>, keepdim: bool) -> PyResult<Self> {
        let dim = dim.map(|d| axis(&self.inner, d)).transpose()?;
        py.detach(|| match dim {
            Some(dim) => self.inner.any_dim(dim, keepdim),
            None if keepdim => self.inner.any()?.reshape(vec![1; self.inner.rank()]),
            None => self.inner.any(),
        })
        .map(Self::from)
        .map_err(input_error)
    }

    #[pyo3(signature=(dim=None, *,keepdim=false))]
    fn all(&self, py: Python<'_>, dim: Option<isize>, keepdim: bool) -> PyResult<Self> {
        let dim = dim.map(|d| axis(&self.inner, d)).transpose()?;
        py.detach(|| match dim {
            Some(dim) => self.inner.all_dim(dim, keepdim),
            None if keepdim => self.inner.all()?.reshape(vec![1; self.inner.rank()]),
            None => self.inner.all(),
        })
        .map(Self::from)
        .map_err(input_error)
    }

    fn mask_select(&self, py: Python<'_>, mask: &Self) -> PyResult<Self> {
        py.detach(|| self.inner.mask_select(&mask.inner))
            .map(Self::from)
            .map_err(input_error)
    }

    fn argwhere(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.argwhere())
            .map(Self::from)
            .map_err(input_error)
    }

    fn nonzero<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let indices = py.detach(|| self.inner.nonzero()).map_err(input_error)?;
        PyTuple::new(py, indices.into_iter().map(Self::from))
    }

    #[pyo3(signature=(num_classes, *, dim=-1, dtype="float32", ignore_index=None))]
    fn one_hot(
        &self,
        py: Python<'_>,
        num_classes: usize,
        dim: isize,
        dtype: &str,
        ignore_index: Option<i64>,
    ) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.inner.one_hot_as(num_classes, dim, dtype, ignore_index))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(num_classes, on_value, off_value, *, dim=-1, dtype="float32", ignore_index=None))]
    fn one_hot_fill(
        &self,
        num_classes: usize,
        on_value: &Bound<'_, PyAny>,
        off_value: &Bound<'_, PyAny>,
        dim: isize,
        dtype: &str,
        ignore_index: Option<i64>,
    ) -> PyResult<Self> {
        let py = on_value.py();
        with_scalar!(dtype_from_name(dtype)?, on_value, off_value, |on, off| py
            .detach(|| {
                self.inner
                    .one_hot_fill(num_classes, dim, on, off, ignore_index)
            }))
        .map(Self::from)
        .map_err(input_error)
    }

    #[pyo3(signature=(other,rtol=1e-5,atol=1e-8,*,equal_nan=false))]
    fn is_close(
        &self,
        py: Python<'_>,
        other: &Self,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> PyResult<Self> {
        py.detach(|| self.inner.is_close(&other.inner, rtol, atol, equal_nan))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(other,rtol=1e-5,atol=1e-8,*,equal_nan=false))]
    fn all_close(
        &self,
        py: Python<'_>,
        other: &Self,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> PyResult<bool> {
        py.detach(|| self.inner.all_close(&other.inner, rtol, atol, equal_nan))
            .map_err(input_error)
    }
}
