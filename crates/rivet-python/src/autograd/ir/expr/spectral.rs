use super::*;

#[pymethods]
impl PyExpr {
    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn fft(&self, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .fft(dim, n, crate::tensor::spectral::parse_norm(norm)?),
        )
    }

    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn ifft(&self, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .ifft(dim, n, crate::tensor::spectral::parse_norm(norm)?),
        )
    }

    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn rfft(&self, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .rfft(dim, n, crate::tensor::spectral::parse_norm(norm)?),
        )
    }

    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn irfft(&self, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .irfft(dim, n, crate::tensor::spectral::parse_norm(norm)?),
        )
    }

    #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
    fn fft_complex(&self, dim: isize, n: Option<usize>, norm: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .fft_complex(dim, n, crate::tensor::spectral::parse_norm(norm)?),
        )
    }

    #[pyo3(signature=(n_fft,hop_length=None,window=None,center=true,onesided=true,norm="backward"))]
    #[allow(clippy::too_many_arguments)]
    fn stft(
        &self,
        n_fft: usize,
        hop_length: Option<usize>,
        window: Option<&PyExpr>,
        center: bool,
        onesided: bool,
        norm: &str,
    ) -> PyResult<Self> {
        let mut options = rivet_core::StftOptions::new(n_fft);
        options.hop_length = hop_length.unwrap_or(options.hop_length);
        options.center = center;
        options.onesided = onesided;
        options.norm = crate::tensor::spectral::parse_norm(norm)?;
        Self::wrap(self.inner.stft(options, window.map(|w| &w.inner)))
    }
}
