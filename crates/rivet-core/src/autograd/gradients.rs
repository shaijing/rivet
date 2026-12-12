//! Independent snapshots from reverse-mode queries.
use super::{AutogradError, AutogradErrorKind};
use crate::{DType, Error, Result, Tensor, TensorId};
use std::collections::{HashMap, hash_map::Entry};

/// Gradient values keyed by logical tensor identity.
///
/// Cloning a tensor preserves its identity. A new view or independently
/// created leaf has its own entry, even if it shares the same storage.
/// This collection does not write to any leaf's persistent gradient slot.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::Gradients};
/// let x = Tensor::full(2f64, (), &Device::Cpu)?.require_grad()?;
/// let mut values: Gradients = x.square()?.gradients()?;
/// let first = values.get(&x).unwrap().clone();
/// values.accumulate(&x, x.ones_like()?)?;
/// assert_eq!(first.to_scalar::<f64>()?, 4.);
/// assert_eq!(values.remove(&x).unwrap().to_scalar::<f64>()?, 5.);
/// assert!(values.is_empty() && x.grad()?.is_none());
/// # Ok::<(), rivet_core::Error>(())
/// ```
#[derive(Debug, Default)]
pub struct Gradients(HashMap<TensorId, Tensor>);

impl Gradients {
    /// Create an empty collection.
    pub fn new() -> Self {
        Self::default()
    }

    pub(super) fn from_map(values: HashMap<TensorId, Tensor>) -> Self {
        Self(values)
    }

    /// Borrow the current value. Clone the immutable handle to retain a
    /// snapshot across later mutations of the collection.
    pub fn get(&self, input: &Tensor) -> Option<&Tensor> {
        self.0.get(&input.id())
    }

    /// Transfer ownership of the gradient, leaving no entry for this input.
    pub fn remove(&mut self, input: &Tensor) -> Option<Tensor> {
        self.0.remove(&input.id())
    }

    /// Whether a gradient for this exact input identity is present.
    pub fn contains(&self, input: &Tensor) -> bool {
        self.0.contains_key(&input.id())
    }

    /// Insert or add a matching gradient without broadcasting. The first
    /// contribution moves into the collection. Later contributions produce
    /// a new value using ordinary tensor addition, preserving old snapshots.
    /// A failed validation or addition leaves the entry unchanged.
    pub fn accumulate(&mut self, input: &Tensor, gradient: Tensor) -> Result<()> {
        let invalid = |kind, reason: String| {
            Error::Autograd(AutogradError {
                kind,
                op: "Gradients.accumulate",
                dtype: input.dtype(),
                reason: reason.into(),
            })
        };
        if !matches!(input.dtype(), DType::F32 | DType::F64) {
            return Err(invalid(
                AutogradErrorKind::BackwardUnsupported,
                format!(
                    "expected a float32 or float64 input, got shape {:?} with dtype {}",
                    input.dims(),
                    input.dtype().name()
                ),
            ));
        }
        if gradient.shape() != input.shape()
            || gradient.dtype() != input.dtype()
            || !gradient.device().same_device(input.device())
        {
            return Err(invalid(
                AutogradErrorKind::SeedMismatch,
                format!(
                    "expected gradient with shape {:?}, dtype {} on {:?}, got shape {:?}, dtype {} on {:?}",
                    input.dims(),
                    input.dtype().name(),
                    input.device(),
                    gradient.dims(),
                    gradient.dtype().name(),
                    gradient.device(),
                ),
            ));
        }
        match self.0.entry(input.id()) {
            Entry::Vacant(slot) => {
                slot.insert(gradient);
            }
            Entry::Occupied(mut slot) => {
                let total = super::accumulation::add_delta(slot.get(), gradient)?;
                slot.insert(total);
            }
        }
        Ok(())
    }

    /// Release every stored gradient while keeping the table capacity.
    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Number of distinct logical inputs in this collection.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether this collection contains no gradients.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
