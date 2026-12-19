use crate::tensor::*;

fn pair((values, indices): (Tensor, Tensor)) -> (PyTensor, PyTensor) {
    (values.into(), indices.into())
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(dim=-1, descending=false))]
    fn argsort(&self, py: Python<'_>, dim: isize, descending: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.argsort(dim, descending))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, descending=false))]
    fn sort(&self, py: Python<'_>, dim: isize, descending: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.sort(dim, descending))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, descending=false))]
    fn sort_with_indices(
        &self,
        py: Python<'_>,
        dim: isize,
        descending: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.sort_with_indices(dim, descending))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(k, dim=-1, largest=true, sorted=true))]
    fn topk(
        &self,
        py: Python<'_>,
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.topk(k, dim, largest, sorted))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(k, dim=-1, largest=true, sorted=true))]
    fn topk_with_indices(
        &self,
        py: Python<'_>,
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.topk_with_indices(k, dim, largest, sorted))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(k, dim=-1, largest=true, sorted=true))]
    fn argtopk(
        &self,
        py: Python<'_>,
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.argtopk(k, dim, largest, sorted))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn min_with_indices(
        &self,
        py: Python<'_>,
        dim: isize,
        keepdim: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.min_with_indices(dim, keepdim))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn max_with_indices(
        &self,
        py: Python<'_>,
        dim: isize,
        keepdim: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.max_with_indices(dim, keepdim))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn median(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.median(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn median_with_indices(
        &self,
        py: Python<'_>,
        dim: isize,
        keepdim: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.median_with_indices(dim, keepdim))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(q, dim=-1, keepdim=false))]
    fn quantile(&self, py: Python<'_>, q: f64, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.quantile(q, dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(p, dim=-1, keepdim=false))]
    fn percentile(&self, py: Python<'_>, p: f64, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.percentile(p, dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn nan_min(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.nan_min(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn nan_max(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.nan_max(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn nan_sum(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.nan_sum(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn nan_mean(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.nan_mean(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }
}
