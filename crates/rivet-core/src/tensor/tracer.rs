//! Tracers can wrap a primal or represent an abstract IR value. Each layer belongs
//! to one transformation invocation, even for repeated transformations.

use std::sync::Arc;

use crate::tensor::{Tensor, Tensor_, TensorId, TensorRepr, TransformContext, TransformFrame};
use crate::{Error, Result, TensorSpec};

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
    Batch(super::batch::BatchTracer),
    Ir(IrTracer),
}

/// Index into the owning frame's values. No storage or compiler handles.
#[derive(Debug)]
pub(super) struct IrTracer {
    value: usize,
}

impl Tracer {
    pub(super) fn primal(&self) -> Option<&Tensor> {
        match &self.value {
            TraceValue::Unresolved(x) | TraceValue::Ad(x, _) => Some(x),
            TraceValue::Jet(jet) => Some(&jet.primal),
            TraceValue::Batch(batch) => Some(&batch.value),
            TraceValue::Ir(_) => None,
        }
    }
}

impl Tensor {
    #[inline]
    pub(crate) fn check_operand(&self, frame: Option<TransformFrame>) -> Result<bool> {
        let TensorRepr::Tracer(t) = &self.0.repr else {
            return Ok(false);
        };
        if frame.is_none()
            || matches!(t.value, TraceValue::Unresolved(_))
            || !TransformContext::contains(t.frame.id)
        {
            self.require_concrete()?;
        }
        Ok(frame == Some(t.frame))
    }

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
        Ok(Self::from_trace(
            frame,
            self.spec().clone(),
            TraceValue::Unresolved(self.clone()),
        ))
    }

    pub(super) fn from_trace(frame: TransformFrame, spec: TensorSpec, value: TraceValue) -> Self {
        Self(Arc::new(Tensor_ {
            id: TensorId::new(),
            spec,
            repr: TensorRepr::Tracer(Tracer { frame, value }),
        }))
    }

    /// Create a storage-free input in the current IR scope.
    pub fn abstract_tracer(spec: TensorSpec) -> Result<Self> {
        spec.shape.checked_elem_count()?;
        let (frame, value) = TransformContext::new_ir_value()?;
        Ok(Self::from_trace(
            frame,
            spec,
            TraceValue::Ir(IrTracer { value }),
        ))
    }

    /// The current layer's frame-local IR value number, if any.
    pub fn ir_value_id(&self) -> Option<usize> {
        match &self.0.repr {
            TensorRepr::Tracer(Tracer {
                value: TraceValue::Ir(ir),
                ..
            }) => Some(ir.value),
            _ => None,
        }
    }

    /// True also for transformation layers wrapping a storage-free input.
    pub fn is_abstract(&self) -> bool {
        self.0.repr.backing().is_err()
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
            TensorRepr::Tracer(t) if Some(t.frame) == TransformContext::current() => {
                t.primal().ok_or(Error::AbstractTracer(t.frame.id))
            }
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
