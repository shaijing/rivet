/// Scaling of a forward or inverse transform of length n.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FftNorm {
    /// Forward is unscaled and inverse is divided by n.
    #[default]
    Backward,
    /// Forward is divided by n and inverse is unscaled.
    Forward,
    /// Divide both directions by sqrt(n).
    Ortho,
}

/// Frame settings for [`crate::Tensor::stft`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StftOptions {
    pub n_fft: usize,
    pub hop_length: usize,
    pub center: bool,
    pub onesided: bool,
    pub norm: FftNorm,
}

impl StftOptions {
    /// Use a quarter-frame hop, zero-centered frames and a one-sided spectrum.
    pub fn new(n_fft: usize) -> Self {
        Self {
            n_fft,
            hop_length: (n_fft / 4).max(1),
            center: true,
            onesided: true,
            norm: FftNorm::Backward,
        }
    }
}
