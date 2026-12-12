//! Real-inner-product adjoints for the trailing [real, imaginary] convention.
use super::Context;
use crate::autograd::{VjpRule, graph::SavedTensor};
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
    TransformAdjoint {
        kind: Transform,
        axis: usize,
        length: usize,
        norm: FftNorm,
    },
    Stft(Arc<Frames>),
    StftAdjoint(Arc<FrameAdjoint>),
}

#[derive(Debug)]
pub(crate) struct Frames {
    options: StftOptions,
    length: usize,
    width: usize,
    signal: Option<Arc<SavedTensor>>,
    window: Option<Arc<SavedTensor>>,
}

#[derive(Debug)]
pub(crate) struct FrameAdjoint {
    options: StftOptions,
    length: usize,
    width: usize,
    window_grad: bool,
    factor: Option<Arc<SavedTensor>>,
    seed: Option<Arc<SavedTensor>>,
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

    pub(in crate::autograd) fn push(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
        d: &Tensor,
        shape: &crate::Shape,
    ) -> Result<Tensor> {
        let ctx = Context(node, d.requires_grad());
        let value = match self {
            Self::Transform {
                kind,
                axis,
                length,
                norm,
                ..
            } => d.spectrum(*axis as isize, Some(*length), *norm, *kind)?,
            Self::TransformAdjoint {
                kind,
                axis,
                length,
                norm,
            } => {
                let width = shape.dims()[*axis];
                spectral::transform_adjoint(d, *axis, *length, width, *norm, *kind)?
                    .record([d], || Ok(VjpRule::Spectral(self.clone())))?
            }
            Self::Stft(plan) => {
                if plan.length == 0 || shape.elem_count() == 0 {
                    Tensor::zeros(shape, d.dtype(), d.device())?
                } else if position == 0 {
                    let w = plan
                        .window
                        .as_deref()
                        .map(|f| ctx.input(f, 1))
                        .transpose()?;
                    d.stft(plan.options, w.as_ref())?
                } else {
                    let x = ctx.input(plan.signal.as_deref().expect("saved STFT signal"), 0)?;
                    x.stft(plan.options, Some(d))?
                }
            }
            Self::StftAdjoint(plan) => {
                // Overlap-add is bilinear in the spectral seed and factor.
                // Each term substitutes its direction in just one slot.
                let (seed, factor) = if position == 0 {
                    (
                        d.clone(),
                        plan.factor
                            .as_deref()
                            .map(|f| ctx.input(f, 1))
                            .transpose()?,
                    )
                } else {
                    (
                        ctx.input(plan.seed.as_deref().expect("saved spectral seed"), 0)?,
                        Some(d.clone()),
                    )
                };
                FrameAdjoint {
                    factor: if position == 0 && seed.requires_grad() {
                        plan.factor.clone()
                    } else {
                        None
                    },
                    seed: None,
                    ..**plan
                }
                .evaluate(&seed, factor.as_ref())?
            }
        };
        Ok(value)
    }

    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Transform {
                kind,
                axis,
                length,
                width,
                norm,
            } => {
                let value =
                    spectral::transform_adjoint(grad, *axis, *length, *width, *norm, *kind)?;
                value.record([grad], || {
                    Ok(VjpRule::Spectral(Self::TransformAdjoint {
                        kind: *kind,
                        axis: *axis,
                        length: *length,
                        norm: *norm,
                    }))
                })
            }
            // Under the real-pair inner product (A*)* = A. Replaying the
            // original transform also restores any padding and truncation.
            Self::TransformAdjoint {
                kind,
                axis,
                length,
                norm,
            } => grad.spectrum(*axis as isize, Some(*length), *norm, *kind),
            Self::Stft(plan) => plan.apply(position, grad, ctx),
            Self::StftAdjoint(plan) => plan.apply(position, grad, ctx),
        }
    }
}

impl Frames {
    fn apply(&self, position: usize, grad: &Tensor, ctx: &Context<'_>) -> Result<Tensor> {
        let window_grad = position == 1;
        let factor = if window_grad {
            &self.signal
        } else {
            &self.window
        };
        let value = spectral::frames_adjoint(
            grad,
            self.options,
            self.length,
            self.width,
            window_grad,
            factor
                .as_ref()
                .map(|s| {
                    let data = s.storage.as_ref().cpu()?;
                    Ok::<_, crate::Error>((data.as_ref(), &*s.layout))
                })
                .transpose()?,
        )?;
        // Empty frame sets and empty signals define an identically zero map.
        if !ctx.recording() || self.length == 0 || grad.elem_count() == 0 {
            return Ok(value);
        }
        let other = factor
            .as_ref()
            .map(|f| ctx.input(f, 1 - position))
            .transpose()?;
        FrameAdjoint {
            options: self.options,
            length: self.length,
            width: self.width,
            window_grad,
            factor: if grad.requires_grad() {
                factor.clone()
            } else {
                None
            },
            seed: None,
        }
        .record(value, grad, other.as_ref())
    }
}

impl FrameAdjoint {
    fn record(mut self, value: Tensor, seed: &Tensor, factor: Option<&Tensor>) -> Result<Tensor> {
        value.record_optional([Some(seed), factor], || {
            if factor.is_some_and(Tensor::requires_grad) {
                self.seed = Some(seed.save_value("stft_backward")?);
            }
            // Reuse a forward snapshot where available. When swapping roles
            // in a mixed pullback the factor is a new incoming cotangent.
            if seed.requires_grad() && self.factor.is_none() {
                self.factor = factor.map(|f| f.save_value("stft_backward")).transpose()?;
            }
            Ok(VjpRule::Spectral(SpectralRule::StftAdjoint(Arc::new(self))))
        })
    }

    fn evaluate(self, seed: &Tensor, factor: Option<&Tensor>) -> Result<Tensor> {
        let run = |data: Option<(crate::CpuStorageRef<'_>, &crate::Layout)>| {
            spectral::frames_adjoint(
                seed,
                self.options,
                self.length,
                self.width,
                self.window_grad,
                data,
            )
        };
        let result = match factor {
            Some(f) => f.with_cpu_storage_inner(|data, layout| run(Some((data, layout))))?,
            None => run(None)?,
        };
        self.record(result, seed, factor)
    }

    fn apply(&self, position: usize, grad: &Tensor, ctx: &Context<'_>) -> Result<Tensor> {
        if position == 0 {
            // Differentiate the inner VJP with respect to its seed.
            let other = self
                .factor
                .as_deref()
                .map(|saved| ctx.input(saved, 1))
                .transpose()?;
            return if self.window_grad {
                other
                    .expect("window VJP requires the saved signal")
                    .stft(self.options, Some(grad))
            } else {
                grad.stft(self.options, other.as_ref())
            };
        }
        // Differentiate with respect to the opposite operand. Exchange
        // signal and window roles, keeping the inner spectral seed fixed.
        let seed = ctx.input(
            self.seed
                .as_deref()
                .expect("mixed STFT VJP requires a seed"),
            0,
        )?;
        Self {
            window_grad: !self.window_grad,
            factor: None,
            seed: None,
            ..*self
        }
        .evaluate(&seed, Some(grad))
    }
}

impl SpectralRule {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        match self {
            Self::Transform { kind, .. } | Self::TransformAdjoint { kind, .. } => (kind.name(), 0),
            Self::Stft(f) => (
                "stft",
                saved_bytes([f.signal.as_deref(), f.window.as_deref()]),
            ),
            Self::StftAdjoint(f) => (
                "stft_backward",
                saved_bytes([f.factor.as_deref(), f.seed.as_deref()]),
            ),
        }
    }
}
