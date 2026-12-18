//! A tracer wraps a primal without copying its allocation. Each layer belongs
//! to one transformation invocation, even for repeated transformations.
use super::{Tensor, Tensor_, TensorId, TensorRepr, TransformContext, TransformFrame};
use crate::{Error, Result};
use std::sync::Arc;

#[derive(Debug)]
pub(super) struct Tracer {
    pub(super) frame: TransformFrame,
    pub(super) value: TraceValue,
}

#[derive(Debug)]
pub(super) enum TraceValue {
    Unresolved(Tensor),
    Ad(Tensor, super::ad::Tangent),
    Jet(super::ad::JetTracer),
}

impl Tracer {
    pub(super) fn primal(&self) -> &Tensor {
        match &self.value {
            TraceValue::Unresolved(x) | TraceValue::Ad(x, _) => x,
            TraceValue::Jet(jet) => &jet.primal,
        }
    }
}

impl Tensor {
    /// Lift this value into the current scope. Lifting twice in the same scope
    /// preserves identity. A nested scope wraps the previous tracer.
    pub fn as_tracer(&self) -> Result<Self> {
        let frame = TransformContext::current().ok_or(Error::NoTransformScope)?;
        if let Some(previous) = self.trace_frame() {
            if previous == frame {
                return Ok(self.clone());
            }
            if !TransformContext::contains(previous.id) {
                return Err(Error::InactiveTracer(previous.id));
            }
        }
        Ok(Self(Arc::new(Tensor_ {
            id: TensorId::new(),
            spec: self.spec().clone(),
            repr: TensorRepr::Tracer(Tracer {
                frame,
                value: TraceValue::Unresolved(self.clone()),
            }),
        })))
    }

    #[inline]
    pub fn is_tracer(&self) -> bool {
        matches!(self.0.repr, TensorRepr::Tracer(_))
    }

    /// The owning frame is available for diagnostics even after the scope ends.
    pub fn trace_frame(&self) -> Option<TransformFrame> {
        match &self.0.repr {
            TensorRepr::Concrete(_) => None,
            TensorRepr::Tracer(tracer) => Some(tracer.frame),
        }
    }

    /// Unwrap just the current layer. Outer tracers and constants pass through.
    pub fn primal(&self) -> Result<&Self> {
        match &self.0.repr {
            TensorRepr::Concrete(_) => Ok(self),
            TensorRepr::Tracer(t) if Some(t.frame) == TransformContext::current() => Ok(t.primal()),
            TensorRepr::Tracer(t) if TransformContext::contains(t.frame.id) => Ok(self),
            TensorRepr::Tracer(t) => Err(Error::InactiveTracer(t.frame.id)),
        }
    }

    #[inline]
    pub(crate) fn require_concrete(&self) -> Result<()> {
        if let TensorRepr::Tracer(t) = &self.0.repr {
            return Err(if TransformContext::contains(t.frame.id) {
                Error::UnresolvedTracer(t.frame.id)
            } else {
                Error::InactiveTracer(t.frame.id)
            });
        }
        Ok(())
    }
}
