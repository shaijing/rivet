use super::*;

#[pymethods]
impl PyExpr {
    #[pyo3(signature=(dim=-1,descending=false))]
    fn sort(&self, dim: isize, descending: bool) -> PyResult<Self> {
        Self::wrap(self.inner.sort(self.axis(dim)?, descending))
    }

    #[pyo3(signature=(dim=-1,descending=false))]
    fn sort_with_indices(&self, dim: isize, descending: bool) -> PyResult<(Self, Self)> {
        self.inner
            .sort_with_indices(self.axis(dim)?, descending)
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    #[pyo3(signature=(k,dim=-1,largest=true,sorted=true))]
    fn topk(&self, k: usize, dim: isize, largest: bool, sorted: bool) -> PyResult<Self> {
        Self::wrap(self.inner.topk(k, self.axis(dim)?, largest, sorted))
    }

    #[pyo3(signature=(k,dim=-1,largest=true,sorted=true))]
    fn topk_with_indices(
        &self,
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    ) -> PyResult<(Self, Self)> {
        self.inner
            .topk_with_indices(k, self.axis(dim)?, largest, sorted)
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    fn cummin(&self, dim: isize) -> PyResult<(Self, Self)> {
        self.inner
            .cummin(self.axis(dim)?)
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    fn cummax(&self, dim: isize) -> PyResult<(Self, Self)> {
        self.inner
            .cummax(self.axis(dim)?)
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    #[pyo3(signature=(dim=-1,keepdim=false))]
    fn min_with_indices(&self, dim: isize, keepdim: bool) -> PyResult<(Self, Self)> {
        self.inner
            .min_with_indices(self.axis(dim)?, keepdim)
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    #[pyo3(signature=(dim=-1,keepdim=false))]
    fn max_with_indices(&self, dim: isize, keepdim: bool) -> PyResult<(Self, Self)> {
        self.inner
            .max_with_indices(self.axis(dim)?, keepdim)
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    #[pyo3(signature=(dim=-1,keepdim=false))]
    fn median_with_indices(&self, dim: isize, keepdim: bool) -> PyResult<(Self, Self)> {
        self.inner
            .median_with_indices(self.axis(dim)?, keepdim)
            .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
            .map_err(invalid)
    }

    #[pyo3(signature=(dim=-1,keepdim=false))]
    fn median(&self, dim: isize, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.median(self.axis(dim)?, keepdim))
    }

    #[pyo3(signature=(q,dim=-1,keepdim=false))]
    fn quantile(&self, q: f64, dim: isize, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.quantile(q, self.axis(dim)?, keepdim))
    }

    #[pyo3(signature=(p,dim=-1,keepdim=false))]
    fn percentile(&self, p: f64, dim: isize, keepdim: bool) -> PyResult<Self> {
        Self::wrap(self.inner.percentile(p, self.axis(dim)?, keepdim))
    }
}
