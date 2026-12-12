//! Loss scaling for F32 master parameters and F64 reference training.
//! All microbatches use the same scale until an optimizer step completes.
use super::{AutogradError, AutogradErrorKind, no_grad};
use crate::{CpuStorageRef, DType, Error, Result, Tensor};

/// Serializable scalar state. Restoring this snapshot never touches a leaf
/// or a gradient slot. Save between optimizer steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossScaleState {
    pub scale: f64,
    pub dynamic: bool,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: usize,
    /// Consecutive finite updates since the last growth or overflow.
    pub growth_tracker: usize,
}

impl Default for LossScaleState {
    fn default() -> Self {
        Self {
            scale: 65536.,
            dynamic: true,
            growth_factor: 2.,
            backoff_factor: 0.5,
            growth_interval: 2000,
            growth_tracker: 0,
        }
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "LossScaler",
        reason,
    }
}

impl LossScaleState {
    fn validate(self) -> Result<()> {
        if !self.scale.is_finite() || self.scale <= 0. {
            return Err(invalid("scale must be finite and positive"));
        }
        if !self.growth_factor.is_finite() || self.growth_factor <= 1. {
            return Err(invalid("growth_factor must be finite and greater than one"));
        }
        if !(self.backoff_factor > 0. && self.backoff_factor < 1.) {
            return Err(invalid(
                "backoff_factor must be strictly between zero and one",
            ));
        }
        if self.growth_interval == 0 {
            return Err(invalid("growth_interval must be positive"));
        }
        if self.growth_tracker >= self.growth_interval
            || (!self.dynamic && self.growth_tracker != 0)
        {
            return Err(invalid(
                "growth_tracker must be below growth_interval and zero for fixed scaling",
            ));
        }
        Ok(())
    }
}

/// Fixed or dynamic loss scaling. Unscaling produces independent gradients
/// without modifying the supplied tensors or clearing leaf slots.
///
/// ```
/// use rivet_core::{Device, Result, Tensor, autograd::LossScaler};
/// let x = Tensor::full(3f32, (), &Device::Cpu)?.require_grad()?;
/// let mut scaler = LossScaler::dynamic(8., 2., 0.5, 1)?;
/// scaler.scale(&x.square()?)?.backward()?;
/// let applied = scaler.step(&[x.grad()?.expect("gradient")], |gradients| {
///     assert_eq!(gradients[0].to_scalar::<f32>()?, 6.);
///     Ok(())
/// })?;
/// assert!(applied);
/// assert_eq!(scaler.get_scale(), 16.);
/// x.zero_grad()?;
/// # Ok::<(), rivet_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct LossScaler(LossScaleState);

impl LossScaler {
    pub fn fixed(scale: f64) -> Result<Self> {
        Self::from_state(LossScaleState {
            scale,
            dynamic: false,
            ..Default::default()
        })
    }

    pub fn dynamic(
        initial_scale: f64,
        growth_factor: f64,
        backoff_factor: f64,
        growth_interval: usize,
    ) -> Result<Self> {
        Self::from_state(LossScaleState {
            scale: initial_scale,
            dynamic: true,
            growth_factor,
            backoff_factor,
            growth_interval,
            growth_tracker: 0,
        })
    }

    pub fn from_state(state: LossScaleState) -> Result<Self> {
        state.validate()?;
        Ok(Self(state))
    }

    pub fn get_scale(&self) -> f64 {
        self.0.scale
    }

    pub fn state(&self) -> LossScaleState {
        self.0
    }

    /// Reject inconsistent snapshots before changing any field.
    pub fn load_state(&mut self, state: LossScaleState) -> Result<()> {
        *self = Self::from_state(state)?;
        Ok(())
    }

    // The same rounded scalar must be used for both operations. Reject
    // scales rounded to zero or infinity instead of corrupting an update.
    fn factor(&self, t: &Tensor) -> Result<f64> {
        match t.dtype() {
            DType::F32 => {
                let value = self.0.scale as f32;
                if !value.is_finite() || value == 0. {
                    return Err(invalid(
                        "scale must remain finite and positive when rounded to float32",
                    ));
                }
                Ok(f64::from(value))
            }
            DType::F64 => Ok(self.0.scale),
            _ => Err(unsupported(t)),
        }
    }

    /// Differentiable multiplication by the current fixed numeric scale.
    pub fn scale(&self, loss: &Tensor) -> Result<Tensor> {
        let factor = self.factor(loss)?;
        if loss.dtype() == DType::F32 {
            loss.mul_scalar(factor as f32)
        } else {
            loss.mul_scalar(factor)
        }
    }

    /// Divide directly, avoiding an intermediate rounded reciprocal.
    pub fn unscale(&self, gradient: &Tensor) -> Result<Tensor> {
        let factor = self.factor(gradient)?;
        if gradient.dtype() == DType::F32 {
            gradient.div_scalar(factor as f32)
        } else {
            gradient.div_scalar(factor)
        }
    }

    /// Check logical elements only, without allocating a mask. Empty tensors
    /// have no non-finite elements. Unsupported dtypes are errors.
    pub fn all_finite(gradients: &[Tensor]) -> Result<bool> {
        let mut finite = true;
        for g in gradients {
            if !matches!(g.dtype(), DType::F32 | DType::F64) {
                return Err(unsupported(g));
            }
            finite = finite
                && g.with_cpu_storage_inner(|data, layout| {
                    macro_rules! check {
                        ($values:expr) => {{
                            if let Some((a, b)) = layout.contiguous_offsets() {
                                $values[a..b].iter().all(|v| v.is_finite())
                            } else {
                                layout.strided_index().all(|i| $values[i].is_finite())
                            }
                        }};
                    }
                    Ok(match data {
                        CpuStorageRef::F32(x) => check!(x),
                        CpuStorageRef::F64(x) => check!(x),
                        _ => return Err(unsupported(g)),
                    })
                })?;
        }
        Ok(finite)
    }

    /// Check the entire scaled batch, unscale it, then check again. Invoke
    /// `update` under no_grad exactly once if all gradients are finite.
    /// Return false on a skipped step. Callback errors preserve scaler state.
    /// The updater is responsible for its own external side effects.
    pub fn step(
        &mut self,
        scaled: &[Tensor],
        update: impl FnOnce(&[Tensor]) -> Result<()>,
    ) -> Result<bool> {
        if scaled.is_empty() {
            return Err(invalid("expected at least one scaled gradient"));
        }
        for t in scaled {
            self.factor(t)?;
        }
        let applied = no_grad(|| -> Result<bool> {
            if !Self::all_finite(scaled)? {
                return Ok(false);
            }
            let gradients = scaled
                .iter()
                .map(|t| self.unscale(t))
                .collect::<Result<Vec<_>>>()?;
            if !Self::all_finite(&gradients)? {
                return Ok(false);
            }
            update(&gradients)?;
            Ok(true)
        })?;
        if self.0.dynamic {
            let f32_batch = scaled.iter().any(|t| t.dtype() == DType::F32);
            self.advance(applied, f32_batch);
        }
        Ok(applied)
    }

    fn advance(&mut self, finite: bool, f32_batch: bool) {
        let state = &mut self.0;
        let multiplier = if finite {
            state.growth_tracker += 1;
            if state.growth_tracker < state.growth_interval {
                return;
            }
            state.growth_factor
        } else {
            state.backoff_factor
        };
        state.growth_tracker = 0;
        // Saturate at representable positive scales for the narrowest
        // participating dtype. Never publish an infinite or zero factor.
        let (min, max) = if f32_batch {
            (f64::from(f32::from_bits(1)), f64::from(f32::MAX))
        } else {
            (f64::from_bits(1), f64::MAX)
        };
        let candidate = (state.scale * multiplier).clamp(min, max);
        // A configured F64 factor just outside this interval may still
        // round to a valid F32 endpoint. Clamping must not increase the
        // scale after an overflow or decrease it after a successful step.
        state.scale = if finite {
            candidate.max(state.scale)
        } else {
            candidate.min(state.scale)
        };
    }
}

fn unsupported(t: &Tensor) -> Error {
    Error::Autograd(AutogradError {
        op: "LossScaler",
        kind: AutogradErrorKind::BackwardUnsupported,
        dtype: t.dtype(),
        reason: format!(
            "expected a float32 or float64 loss or gradient, got shape {:?} on {:?}",
            t.dims(),
            t.device()
        )
        .into(),
    })
}
