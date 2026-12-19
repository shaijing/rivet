use rivet_core::{FftNorm, StftOptions};

use crate::tensor::*;

pub(super) fn parse_norm(norm: &str) -> PyResult<FftNorm> {
    match norm {
        "backward" => Ok(FftNorm::Backward),
        "forward" => Ok(FftNorm::Forward),
        "ortho" => Ok(FftNorm::Ortho),
        _ => Err(PyValueError::new_err(
            "norm must be backward, forward or ortho",
        )),
    }
}

macro_rules! transforms {
    ($($name:ident),+) => {
        #[pymethods]
        impl PyTensor {
            $(
                #[pyo3(signature=(dim=-1,n=None,norm="backward"))]
                fn $name(&self, py:Python<'_>,dim:isize,n:Option<usize>,norm:&str)->PyResult<Self>{
                    let norm=parse_norm(norm)?;
                    py.detach(|| self.inner.$name(dim,n,norm)).map(Self::from).map_err(input_error)
                }
            )+
        }
    }
}
transforms!(fft, fft_complex, ifft, rfft, irfft);

#[pymethods]
impl PyTensor {
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(n_fft,hop_length=None,window=None,*,center=true,onesided=true,norm="backward"))]
    fn stft(
        &self,
        py: Python<'_>,
        n_fft: usize,
        hop_length: Option<usize>,
        window: Option<&Self>,
        center: bool,
        onesided: bool,
        norm: &str,
    ) -> PyResult<Self> {
        let mut options = StftOptions::new(n_fft);
        options.hop_length = hop_length.unwrap_or(options.hop_length);
        options.center = center;
        options.onesided = onesided;
        options.norm = parse_norm(norm)?;
        py.detach(|| self.inner.stft(options, window.map(|x| &x.inner)))
            .map(Self::from)
            .map_err(input_error)
    }
}
