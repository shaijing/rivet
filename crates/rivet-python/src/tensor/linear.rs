use crate::tensor::*;

#[pymethods]
impl PyTensor {
    /// Return a shared view with the selected diagonal as the last axis.
    #[pyo3(signature = (offset=0, dim1=-2, dim2=-1))]
    fn diagonal(&self, py: Python<'_>, offset: isize, dim1: isize, dim2: isize) -> PyResult<Self> {
        let dim1 = axis(&self.inner, dim1)?;
        let dim2 = axis(&self.inner, dim2)?;
        py.detach(|| self.inner.diagonal(offset, dim1, dim2))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Extract a matrix diagonal or embed a vector into a square matrix.
    #[pyo3(signature = (offset=0))]
    fn diag(&self, py: Python<'_>, offset: isize) -> PyResult<Self> {
        py.detach(|| self.inner.diag(offset))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Sum a diagonal over two distinct axes.
    #[pyo3(signature = (offset=0, dim1=-2, dim2=-1))]
    fn trace(&self, py: Python<'_>, offset: isize, dim1: isize, dim2: isize) -> PyResult<Self> {
        let dim1 = axis(&self.inner, dim1)?;
        let dim2 = axis(&self.inner, dim2)?;
        py.detach(|| self.inner.trace(offset, dim1, dim2))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Keep the lower triangle of each matrix, zeroing other entries.
    #[pyo3(signature = (diagonal=0))]
    fn tril(&self, py: Python<'_>, diagonal: isize) -> PyResult<Self> {
        py.detach(|| self.inner.tril(diagonal))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Keep the upper triangle of each matrix, zeroing other entries.
    #[pyo3(signature = (diagonal=0))]
    fn triu(&self, py: Python<'_>, diagonal: isize) -> PyResult<Self> {
        py.detach(|| self.inner.triu(diagonal))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Return a U8 mask of entries excluded by tril.
    #[staticmethod]
    #[pyo3(signature = (shape, diagonal=0, *, device="cpu"))]
    fn tril_mask(
        py: Python<'_>,
        shape: Vec<usize>,
        diagonal: isize,
        device: &str,
    ) -> PyResult<Self> {
        let device = device_from_name(device)?;
        py.detach(|| Tensor::tril_mask(shape, diagonal, &device))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Return a U8 mask of entries excluded by triu.
    #[staticmethod]
    #[pyo3(signature = (shape, diagonal=0, *, device="cpu"))]
    fn triu_mask(
        py: Python<'_>,
        shape: Vec<usize>,
        diagonal: isize,
        device: &str,
    ) -> PyResult<Self> {
        let device = device_from_name(device)?;
        py.detach(|| Tensor::triu_mask(shape, diagonal, &device))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Reduce an axis by the p-norm. Zero counts nonzeros and infinity takes max absolute value.
    #[pyo3(signature = (dim=-1, p=2.0, keepdim=false))]
    fn vector_norm(&self, py: Python<'_>, dim: isize, p: f64, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.vector_norm(dim, p, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Divide by max(norm, eps) along an axis, preserving zero vectors.
    #[pyo3(signature = (dim=-1, p=2.0, eps=1e-12))]
    fn normalize(&self, py: Python<'_>, dim: isize, p: f64, eps: f64) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.normalize(dim, p, eps))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Broadcast inputs, normalize each vector separately, and reduce their dot product.
    #[pyo3(signature = (other, dim=-1, eps=1e-8))]
    fn cosine_similarity(
        &self,
        py: Python<'_>,
        other: &Self,
        dim: isize,
        eps: f64,
    ) -> PyResult<Self> {
        let dim = axis(
            if self.inner.rank() >= other.inner.rank() {
                &self.inner
            } else {
                &other.inner
            },
            dim,
        )?;
        py.detach(|| self.inner.cosine_similarity(&other.inner, dim, eps))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Compute the cross product along a broadcast axis of length three.
    #[pyo3(signature = (other, dim=-1))]
    fn cross(&self, py: Python<'_>, other: &Self, dim: isize) -> PyResult<Self> {
        let dim = axis(
            if self.inner.rank() >= other.inner.rank() {
                &self.inner
            } else {
                &other.inner
            },
            dim,
        )?;
        py.detach(|| self.inner.cross(&other.inner, dim))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Compute covariance over observations on dim with divisor size(dim) - correction.
    #[pyo3(signature = (dim=-1, correction=1))]
    fn cov(&self, py: Python<'_>, dim: isize, correction: usize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.cov(dim, correction))
            .map(Self::from)
            .map_err(input_error)
    }
}
