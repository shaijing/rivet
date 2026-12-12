//! Real-inner-product adjoints for the trailing [real, imaginary] convention.
use crate::autograd::graph::SavedTensor;
use crate::cpu_backend::spectral::{self, Transform};
use crate::{FftNorm, Result, StftOptions, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum SpectralRule {
    // The transform is linear. In particular the input allocation is not needed.
    Transform {
        kind: Transform,
        axis: usize,
        length: usize,
        width: usize,
        norm: FftNorm,
    },
    Stft(Arc<Frames>),
}

#[derive(Debug)]
pub(crate) struct Frames {
    options: StftOptions,
    length: usize,
    width: usize,
    signal: Option<Arc<SavedTensor>>,
    window: Option<Arc<SavedTensor>>,
}

impl SpectralRule {
    pub(crate) fn stft(
        x: &Tensor,
        window: Option<&Tensor>,
        options: StftOptions,
        frames: usize,
    ) -> Result<Self> {
        // Each requested position only depends on the other operand.
        let used = frames > 0 && x.elem_count() > 0;
        let signal = (used && window.is_some_and(Tensor::requires_grad))
            .then(|| x.save_value("stft"))
            .transpose()?;
        let saved_window = window
            .filter(|_| used && x.requires_grad())
            .map(|w| w.save_value("stft"))
            .transpose()?;
        Ok(Self::Stft(Arc::new(Frames {
            options,
            length: x.dims()[x.rank() - 1],
            width: window.map_or(options.n_fft, Tensor::elem_count),
            signal,
            window: saved_window,
        })))
    }

    pub(crate) fn apply(&self, position: usize, grad: &Tensor) -> Result<Tensor> {
        match self {
            Self::Transform {
                kind,
                axis,
                length,
                width,
                norm,
            } => spectral::transform_adjoint(grad, *axis, *length, *width, *norm, *kind),
            Self::Stft(plan) => {
                let window_grad = position == 1;
                let factor = if window_grad {
                    &plan.signal
                } else {
                    &plan.window
                };
                spectral::frames_adjoint(
                    grad,
                    plan.options,
                    plan.length,
                    plan.width,
                    window_grad,
                    factor.as_ref().map(|s| (s.storage.as_ref(), &s.layout)),
                )
            }
        }
    }
}
