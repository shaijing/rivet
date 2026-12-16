//! One-dimensional spectral transforms. Complex values are stored as a
//! trailing axis of length two, ordered [real, imaginary].
use crate::tensor::storage::spectral;
use crate::tensor::{Tensor, axis::resolve};
use crate::{DType, Error, Result};

crate::tensor::ops::define_ops! { Spectral;
    Fft => Tensor::fft, F32F64, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op;
    FftComplex => Tensor::fft_complex, F32F64, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op;
    Ifft => Tensor::ifft, F32F64, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op;
    Rfft => Tensor::rfft, F32F64, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op;
    Irfft => Tensor::irfft, F32F64, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op;
    Stft => Tensor::stft, F32F64, Kernel, Range(1, 2) -> Tensor [options] => spectral_op;
}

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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Transform {
    Real,
    Complex,
    Inverse,
    OneSided,
    InverseReal,
}

impl Transform {
    pub(crate) fn name(self) -> &'static str {
        use crate::OpId;
        match self {
            Self::Real => OpId::Fft,
            Self::Complex => OpId::FftComplex,
            Self::Inverse => OpId::Ifft,
            Self::OneSided => OpId::Rfft,
            Self::InverseReal => OpId::Irfft,
        }
        .name()
    }

    pub(crate) fn complex_input(self) -> bool {
        matches!(self, Self::Complex | Self::Inverse | Self::InverseReal)
    }
}

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

impl Tensor {
    /// Full complex spectrum of a real signal. Appends a [real, imaginary] axis.
    pub fn fft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, Transform::Real)
    }
    /// Full complex spectrum of a [real, imaginary] pair tensor. The signed
    /// axis is resolved without counting the trailing pair axis.
    pub fn fft_complex(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, Transform::Complex)
    }
    /// Invert a full complex spectrum, retaining the trailing pair axis.
    pub fn ifft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, Transform::Inverse)
    }
    /// One-sided complex spectrum of a real input, keeping n / 2 + 1 bins.
    pub fn rfft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, Transform::OneSided)
    }
    /// Invert a one-sided spectrum. Set n explicitly for odd original lengths.
    pub fn irfft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        self.spectrum(dim, n, norm, Transform::InverseReal)
    }

    fn spectrum(
        &self,
        dim: isize,
        n: Option<usize>,
        norm: FftNorm,
        kind: Transform,
    ) -> Result<Self> {
        let op = kind.name();
        self.check_spectral_dtype(op)?;
        let (shape, axis, length) = spectrum_shape(self.dims(), dim, n, kind)?;
        spectral::transform(self, shape, axis, length, norm, kind)
    }

    fn check_spectral_dtype(&self, op: &'static str) -> Result<()> {
        if !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op,
                dtype: self.dtype(),
            });
        }
        Ok(())
    }

    /// Window the last axis and return [..., frequency, frame, 2].
    /// Centering uses zero padding. Short windows are centered in the frame.
    pub fn stft(&self, options: StftOptions, window: Option<&Self>) -> Result<Self> {
        self.check_spectral_dtype("stft")?;
        let (&length, leading) = self.dims().split_last().ok_or(Error::InvalidRank {
            expected: 1,
            actual: 0,
        })?;
        let n = options.n_fft;
        if n == 0 || options.hop_length == 0 {
            return Err(invalid("stft", "n_fft and hop_length must be positive"));
        }
        if let Some(w) = window {
            if !self.device().same_device(w.device()) {
                return Err(Error::DeviceMismatch);
            }
            if self.dtype() != w.dtype() {
                return Err(Error::DTypeMismatch {
                    lhs: self.dtype(),
                    rhs: w.dtype(),
                });
            }
            if w.rank() != 1 || w.elem_count() == 0 || w.elem_count() > n {
                return Err(invalid(
                    "stft",
                    "expected a window of length 1 through n_fft",
                ));
            }
        }
        let pad = if options.center { n / 2 } else { 0 };
        let padded = length
            .checked_add(2 * pad)
            .ok_or(Error::ShapeElementCountOverflow)?;
        let frames = if padded < n {
            0
        } else {
            1 + (padded - n) / options.hop_length
        };
        let bins = if options.onesided { n / 2 + 1 } else { n };
        let mut shape = leading.to_vec();
        shape.extend([bins, frames, 2]);
        spectral::frames(self, shape, options, window)
    }
}

pub(super) fn spectrum_shape(
    dims: &[usize],
    dim: isize,
    n: Option<usize>,
    kind: Transform,
) -> Result<(Vec<usize>, usize, usize)> {
    let op = kind.name();
    let mut shape = dims.to_vec();
    if kind.complex_input() && shape.pop() != Some(2) {
        return Err(invalid(
            op,
            "expected a trailing [real, imaginary] axis of length 2",
        ));
    }
    let axis = resolve(dim, shape.len())?;
    let length = match n {
        Some(n) => n,
        None if kind == Transform::InverseReal => shape[axis]
            .saturating_sub(1)
            .checked_mul(2)
            .ok_or(Error::ShapeElementCountOverflow)?,
        None => shape[axis],
    };
    if length == 0 {
        return Err(invalid(op, "transform length must be positive"));
    }
    shape[axis] = if kind == Transform::OneSided {
        length / 2 + 1
    } else {
        length
    };
    if kind != Transform::InverseReal {
        shape.push(2);
    }
    Ok((shape, axis, length))
}
