use super::*;

pub(super) fn reduction_axes(
    tensor: &Tensor,
    dim: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<isize>> {
    let Some(dim) = dim else {
        return Ok((0..tensor.rank() as isize).collect());
    };
    if let Ok(axis) = dim.extract::<isize>() {
        Ok(vec![axis])
    } else {
        dim.extract::<Vec<isize>>()
    }
}

fn pair((values, other): (Tensor, Tensor)) -> (PyTensor, PyTensor) {
    (values.into(), other.into())
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    fn sum(&self, py: Python<'_>, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        // For tracked inputs use the global reduction even at rank zero or one.
        // The general multi-axis path treats a scalar as an identity.
        if dim.is_none() && !keepdim && self.inner.requires_grad() {
            return py
                .detach(|| self.inner.sum_all())
                .map(Self::from)
                .map_err(input_error);
        }
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.sum_dims(&axes, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false))]
    fn min(&self, py: Python<'_>, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.min_dims(&axes, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false))]
    fn max(&self, py: Python<'_>, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.max_dims(&axes, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false))]
    fn mean(
        &self,
        py: Python<'_>,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.mean_dims(&axes, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false))]
    fn prod(
        &self,
        py: Python<'_>,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.prod_dims(&axes, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (dims=None, *, keepdim=false))]
    fn log_sum_exp(
        &self,
        py: Python<'_>,
        dims: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        let axes = reduction_axes(&self.inner, dims)?;
        py.detach(|| self.inner.log_sum_exp_dims(&axes, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false, correction=1))]
    fn var(
        &self,
        py: Python<'_>,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
        correction: usize,
    ) -> PyResult<Self> {
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.var_dims(&axes, keepdim, correction))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false, correction=1))]
    fn std(
        &self,
        py: Python<'_>,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
        correction: usize,
    ) -> PyResult<Self> {
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.std_dims(&axes, keepdim, correction))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false, correction=1))]
    fn var_mean(
        &self,
        py: Python<'_>,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
        correction: usize,
    ) -> PyResult<(Self, Self)> {
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.var_mean_dims(&axes, keepdim, correction))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature = (dim=None, *, keepdim=false, correction=1))]
    fn std_mean(
        &self,
        py: Python<'_>,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
        correction: usize,
    ) -> PyResult<(Self, Self)> {
        let axes = reduction_axes(&self.inner, dim)?;
        py.detach(|| self.inner.std_mean_dims(&axes, keepdim, correction))
            .map(pair)
            .map_err(input_error)
    }

    fn cumsum(&self, py: Python<'_>, dim: isize) -> PyResult<Self> {
        // Legacy scalar cumsum accepts its implicit single axis.
        let dim = if self.inner.rank() == 0 && matches!(dim, 0 | -1) {
            0
        } else {
            axis(&self.inner, dim)?
        };
        py.detach(|| self.inner.cumsum(dim))
            .map(Self::from)
            .map_err(input_error)
    }

    fn cumprod(&self, py: Python<'_>, dim: isize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.cumprod(dim))
            .map(Self::from)
            .map_err(input_error)
    }

    fn cummin(&self, py: Python<'_>, dim: isize) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.cummin(dim))
            .map(pair)
            .map_err(input_error)
    }

    fn cummax(&self, py: Python<'_>, dim: isize) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.cummax(dim))
            .map(pair)
            .map_err(input_error)
    }
}
