use super::*;

#[pymethods]
impl PyExpr {
    fn affine(&self, mul: f64, add: f64) -> PyResult<Self> {
        Self::wrap(self.inner.affine(mul, add))
    }

    #[pyo3(signature=(alpha=1.))]
    fn elu(&self, alpha: f64) -> PyResult<Self> {
        Self::wrap(self.inner.elu(alpha))
    }

    fn powi_scalar(&self, exponent: usize) -> PyResult<Self> {
        Self::wrap(self.inner.powi_scalar(
            u32::try_from(exponent).map_err(|_| PyValueError::new_err("exponent exceeds u32"))?,
        ))
    }

    #[pyo3(signature=(nan=0.,posinf=None,neginf=None))]
    fn nan_to_num(&self, nan: f64, posinf: Option<f64>, neginf: Option<f64>) -> PyResult<Self> {
        Self::wrap(self.inner.nan_to_num(nan, posinf, neginf))
    }

    #[pyo3(signature=(min=None,max=None))]
    fn clamp(&self, min: Option<f64>, max: Option<f64>) -> PyResult<Self> {
        match (min, max) {
            (Some(l), Some(r)) => Self::wrap(self.inner.clamp(l, r)),
            (Some(l), None) => self.clamp_min(l),
            (None, Some(r)) => self.clamp_max(r),
            _ => Err(PyValueError::new_err("expected at least one bound")),
        }
    }

    #[pyo3(signature=(min=None,max=None))]
    fn clamp_tensor(&self, min: Option<&PyExpr>, max: Option<&PyExpr>) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .clamp_tensor(min.map(|a| &a.inner), max.map(|a| &a.inner)),
        )
    }

    fn clamp_min(&self, min: f64) -> PyResult<Self> {
        Self::wrap(self.inner.clamp_min(min))
    }

    fn clamp_max(&self, max: f64) -> PyResult<Self> {
        Self::wrap(self.inner.clamp_max(max))
    }

    #[pyo3(signature=(diagonal=0))]
    fn tril(&self, diagonal: isize) -> PyResult<Self> {
        Self::wrap(self.inner.tril(diagonal))
    }

    #[pyo3(signature=(diagonal=0))]
    fn triu(&self, diagonal: isize) -> PyResult<Self> {
        Self::wrap(self.inner.triu(diagonal))
    }

    fn norm(&self) -> PyResult<Self> {
        Self::wrap(self.inner.norm())
    }

    fn norm_l1(&self) -> PyResult<Self> {
        Self::wrap(self.inner.norm_l1())
    }

    fn mask_fill(&self, mask: &PyExpr, value: f64) -> PyResult<Self> {
        Self::wrap(self.inner.mask_fill(&mask.inner, value))
    }

    #[pyo3(signature=(mask,dim=None,keepdim=false))]
    fn masked_sum(
        &self,
        mask: &PyExpr,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .masked_sum(&mask.inner, &self.axes(dim)?, keepdim),
        )
    }

    #[pyo3(signature=(mask,dim=None,keepdim=false))]
    fn masked_mean(
        &self,
        mask: &PyExpr,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .masked_mean(&mask.inner, &self.axes(dim)?, keepdim),
        )
    }

    #[pyo3(signature=(dim,keepdim=false))]
    fn nan_min(&self, dim: isize, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.nan_min(self.axis(dim)?, keepdim))
    }

    #[pyo3(signature=(dim,keepdim=false))]
    fn nan_max(&self, dim: isize, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.nan_max(self.axis(dim)?, keepdim))
    }

    #[pyo3(signature=(dim,keepdim=false))]
    fn nan_sum(&self, dim: isize, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.nan_sum(self.axis(dim)?, keepdim))
    }

    #[pyo3(signature=(dim,keepdim=false))]
    fn nan_mean(&self, dim: isize, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.nan_mean(self.axis(dim)?, keepdim))
    }

    #[pyo3(signature=(dim=None,keepdim=false))]
    fn prod(&self, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.prod(&self.axes(dim)?, keepdim))
    }

    fn cumsum(&self, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.cumsum(self.axis(dim)?))
    }

    fn cumprod(&self, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.cumprod(self.axis(dim)?))
    }

    fn take(&self, indexes: &PyTensor, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.take(&indexes.inner, self.axis(dim)?))
    }

    fn embedding(&self, indexes: &PyTensor) -> PyResult<Self> {
        Self::wrap(self.inner.embedding(&indexes.inner))
    }

    fn gather_nd(&self, indexes: &PyTensor) -> PyResult<Self> {
        Self::wrap(self.inner.gather_nd(&indexes.inner))
    }

    fn mask_select(&self, mask: &PyTensor) -> PyResult<Self> {
        Self::wrap(self.inner.mask_select(&mask.inner))
    }

    fn slice_scatter(&self, source: &PyExpr, dim: isize, start: usize) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .slice_scatter(&source.inner, self.axis(dim)?, start),
        )
    }

    fn slice_scatter0(&self, source: &PyExpr, start: usize) -> PyResult<Self> {
        Self::wrap(self.inner.slice_scatter0(&source.inner, start))
    }

    fn slice_assign(&self, key: &Bound<'_, PyAny>, source: &PyExpr) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .slice_assign(&crate::tensor::advanced::basic_key(key)?, &source.inner),
        )
    }

    fn slice_fill(&self, key: &Bound<'_, PyAny>, value: f64) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .slice_fill(&crate::tensor::advanced::basic_key(key)?, value),
        )
    }

    fn select_assign(&self, indexes: &PyTensor, source: &PyExpr, dim: isize) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .select_assign(&indexes.inner, &source.inner, self.axis(dim)?),
        )
    }

    fn scatter(&self, indexes: &PyTensor, source: &PyExpr, dim: isize) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .scatter(&indexes.inner, &source.inner, self.axis(dim)?),
        )
    }

    #[pyo3(signature=(indexes,source,add=false))]
    fn scatter_nd(&self, indexes: &PyTensor, source: &PyExpr, add: bool) -> PyResult<Self> {
        Self::wrap(self.inner.scatter_nd(&indexes.inner, &source.inner, add))
    }

    fn powi(&self, exponents: &PyTensor) -> PyResult<Self> {
        Self::wrap(self.inner.powi(&exponents.inner))
    }

    fn floor(&self) -> PyResult<Self> {
        Self::wrap(self.inner.floor())
    }
}
