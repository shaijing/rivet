//! One-dimensional spectral transforms. Complex values are stored as a
//! trailing axis of length two, ordered [real, imaginary].

use crate::OpParams;
use crate::tensor::{Tensor, axis::resolve};
use crate::{Error, Result};

crate::tensor::ops::define_ops! { Spectral;
    203: Fft => Tensor::fft, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured;
    204: FftComplex => Tensor::fft_complex, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured;
    205: Ifft => Tensor::ifft, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured;
    206: Rfft => Tensor::rfft, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured;
    207: Irfft => Tensor::irfft, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured;
    208: Stft => Tensor::stft, Kernel, Range(1, 2) -> Tensor [options] => spectral_op, Structured;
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
    pub(crate) fn for_op(id: crate::OpId) -> Option<Self> {
        use crate::OpId::*;
        Some(match id {
            Fft => Self::Real,
            FftComplex => Self::Complex,
            Ifft => Self::Inverse,
            Rfft => Self::OneSided,
            Irfft => Self::InverseReal,
            _ => return None,
        })
    }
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
        let _scope = defs::Fft.enter();
        crate::tensor::ops::special::output::<markers::Fft>(
            &[self],
            &OpParams::Fft { dim, n, norm },
        )
    }

    /// Full complex spectrum of a [real, imaginary] pair tensor. The signed
    /// axis is resolved without counting the trailing pair axis.
    pub fn fft_complex(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        let _scope = defs::FftComplex.enter();
        crate::tensor::ops::special::output::<markers::FftComplex>(
            &[self],
            &OpParams::Fft { dim, n, norm },
        )
    }

    /// Invert a full complex spectrum, retaining the trailing pair axis.
    pub fn ifft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        let _scope = defs::Ifft.enter();
        crate::tensor::ops::special::output::<markers::Ifft>(
            &[self],
            &OpParams::Fft { dim, n, norm },
        )
    }

    /// One-sided complex spectrum of a real input, keeping n / 2 + 1 bins.
    pub fn rfft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        let _scope = defs::Rfft.enter();
        crate::tensor::ops::special::output::<markers::Rfft>(
            &[self],
            &OpParams::Fft { dim, n, norm },
        )
    }

    /// Invert a one-sided spectrum. Set n explicitly for odd original lengths.
    pub fn irfft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        let _scope = defs::Irfft.enter();
        crate::tensor::ops::special::output::<markers::Irfft>(
            &[self],
            &OpParams::Fft { dim, n, norm },
        )
    }

    /// Window the last axis and return [..., frequency, frame, 2].
    /// Centering uses zero padding. Short windows are centered in the frame.
    pub fn stft(&self, options: StftOptions, window: Option<&Self>) -> Result<Self> {
        let _scope = defs::Stft.enter();
        if let Some(window) = window {
            crate::tensor::ops::special::output::<markers::Stft>(
                &[self, window],
                &OpParams::Stft { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::Stft>(
                &[self],
                &OpParams::Stft { options },
            )
        }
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
