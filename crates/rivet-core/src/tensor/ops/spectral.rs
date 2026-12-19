//! One-dimensional spectral transforms. Complex values are stored as a
//! trailing axis of length two, ordered [real, imaginary].

use crate::OpParams;
use crate::tensor::ops::Eager;
use crate::tensor::{Tensor, axis::resolve};
use crate::{Error, Result};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Spectral;
    203: Fft => Tensor::fft, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured jvp(Linear) ir(Fft "rivet.fft") lowering(Decomposition, cpu);
    204: FftComplex => Tensor::fft_complex, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured jvp(Linear) ir(Fft "rivet.fft_complex") lowering(Decomposition, cpu);
    205: Ifft => Tensor::ifft, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured jvp(Linear) ir(Fft "rivet.ifft") lowering(Decomposition, cpu);
    206: Rfft => Tensor::rfft, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured jvp(Linear) ir(Fft "rivet.rfft") lowering(Decomposition, cpu);
    207: Irfft => Tensor::irfft, Kernel, Fixed(1) -> Tensor [dim, n, norm] => spectral_op, Structured jvp(Linear) ir(Fft "rivet.irfft") lowering(Decomposition, cpu);
    208: Stft => Tensor::stft, Kernel, Range(1, 2) -> Tensor [options] => spectral_op, Structured jvp(Custom) jet(Recurrence) ir(Stft "rivet.stft") lowering(Decomposition, cpu);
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
        bind(primitives::Fft, [self], (dim, n, norm))
    }

    /// Full complex spectrum of a [real, imaginary] pair tensor. The signed
    /// axis is resolved without counting the trailing pair axis.
    pub fn fft_complex(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        bind(primitives::FftComplex, [self], (dim, n, norm))
    }

    /// Invert a full complex spectrum, retaining the trailing pair axis.
    pub fn ifft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        bind(primitives::Ifft, [self], (dim, n, norm))
    }

    /// One-sided complex spectrum of a real input, keeping n / 2 + 1 bins.
    pub fn rfft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        bind(primitives::Rfft, [self], (dim, n, norm))
    }

    /// Invert a one-sided spectrum. Set n explicitly for odd original lengths.
    pub fn irfft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        bind(primitives::Irfft, [self], (dim, n, norm))
    }

    /// Window the last axis and return [..., frequency, frame, 2].
    /// Centering uses zero padding. Short windows are centered in the frame.
    pub fn stft(&self, options: StftOptions, window: Option<&Self>) -> Result<Self> {
        bind(primitives::Stft, (self, window), options)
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

impl Eager<[&Tensor; 1], (isize, Option<usize>, FftNorm)> for primitives::Fft {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, n, norm): (isize, Option<usize>, FftNorm),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Fft>(
            &[this],
            &OpParams::Fft { dim, n, norm },
        )
    }
}

impl Eager<[&Tensor; 1], (isize, Option<usize>, FftNorm)> for primitives::FftComplex {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, n, norm): (isize, Option<usize>, FftNorm),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::FftComplex>(
            &[this],
            &OpParams::Fft { dim, n, norm },
        )
    }
}

impl Eager<[&Tensor; 1], (isize, Option<usize>, FftNorm)> for primitives::Ifft {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, n, norm): (isize, Option<usize>, FftNorm),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Ifft>(
            &[this],
            &OpParams::Fft { dim, n, norm },
        )
    }
}

impl Eager<[&Tensor; 1], (isize, Option<usize>, FftNorm)> for primitives::Rfft {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, n, norm): (isize, Option<usize>, FftNorm),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Rfft>(
            &[this],
            &OpParams::Fft { dim, n, norm },
        )
    }
}

impl Eager<[&Tensor; 1], (isize, Option<usize>, FftNorm)> for primitives::Irfft {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, n, norm): (isize, Option<usize>, FftNorm),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Irfft>(
            &[this],
            &OpParams::Fft { dim, n, norm },
        )
    }
}

impl Eager<(&Tensor, Option<&Tensor>), StftOptions> for primitives::Stft {
    type Output = Tensor;

    fn eager(
        self,
        (this, window): (&Tensor, Option<&Tensor>),
        options: StftOptions,
    ) -> Result<Self::Output> {
        if let Some(window) = window {
            crate::tensor::ops::special::output::<markers::Stft>(
                &[this, window],
                &OpParams::Stft { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::Stft>(
                &[this],
                &OpParams::Stft { options },
            )
        }
    }
}
