use crate::tensor::*;

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(minlength=0, *, weights=None, max_bins=16_777_216))]
    fn bincount(
        &self,
        py: Python<'_>,
        minlength: usize,
        weights: Option<&Self>,
        max_bins: usize,
    ) -> PyResult<Self> {
        py.detach(|| {
            self.inner
                .bincount(minlength, weights.map(|w| &w.inner), max_bins)
        })
        .map(Self::from)
        .map_err(input_error)
    }

    #[pyo3(signature=(bins=10, *, range=None, weights=None))]
    fn histogram(
        &self,
        py: Python<'_>,
        bins: usize,
        range: Option<(f64, f64)>,
        weights: Option<&Self>,
    ) -> PyResult<(Self, Self)> {
        py.detach(|| self.inner.histogram(bins, range, weights.map(|w| &w.inner)))
            .map(|(a, b)| (a.into(), b.into()))
            .map_err(input_error)
    }

    fn unique_with_counts(&self, py: Python<'_>) -> PyResult<(Self, Self)> {
        py.detach(|| self.inner.unique_with_counts())
            .map(|(a, b)| (a.into(), b.into()))
            .map_err(input_error)
    }
}
