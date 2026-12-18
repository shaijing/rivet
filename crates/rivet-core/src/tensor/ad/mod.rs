//! Forward differentiation and transposition of linearized tensor programs.
mod api;
mod dense;
pub use dense::{DerivativeTree, hessian, jacfwd, jacrev};
mod jet;
pub use jet::{jet, jet_with_options};
mod linear;
mod rules;

use super::{
    Tensor_, TensorId, TensorRepr,
    ops::{Eager, PrimitiveInputs},
    tracer::Tracer,
};
use crate::{Error, Result, Tensor, TransformContext as Context, TransformFrame};
pub use api::{DiffValue, LinearMap, Pullback, grad, jvp, linearize, value_and_grad, vjp};
use std::sync::Arc;

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "autodiff",
        reason,
    }
}

// Zero needs no allocation. Its spec is supplied by the paired primal.
// The same rules can either evaluate a direction or build a linear program.
#[derive(Clone, Debug)]
pub(super) enum Tangent {
    Zero,
    Value(Tensor),
    Linear(linear::Variable),
}

impl Tensor {
    #[inline]
    pub(in crate::tensor) fn check_operand(&self, frame: Option<TransformFrame>) -> Result<bool> {
        let TensorRepr::Tracer(t) = &self.0.repr else {
            return Ok(false);
        };
        if frame.is_none() || t.tangent.is_none() || !Context::contains(t.frame.id) {
            self.require_concrete()?;
        }
        Ok(frame == Some(t.frame))
    }

    fn split_ad(&self, frame: TransformFrame) -> (&Self, Tangent) {
        match &self.0.repr {
            TensorRepr::Tracer(t) if t.frame == frame => {
                (&t.primal, t.tangent.clone().unwrap_or(Tangent::Zero))
            }
            _ => (self, Tangent::Zero),
        }
    }

    fn lift_ad(self, frame: TransformFrame, tangent: Tangent) -> Result<Self> {
        match &tangent {
            Tangent::Zero => return Ok(self),
            Tangent::Value(dx) if dx.spec() != self.spec() => {
                return Err(invalid("tangent must match primal shape, dtype and device"));
            }
            _ => {}
        }
        Ok(Self(Arc::new(Tensor_ {
            id: TensorId::new(),
            spec: self.spec().clone(),
            repr: TensorRepr::Tracer(Tracer {
                frame,
                primal: self,
                tangent: Some(tangent),
            }),
        })))
    }
}

pub(crate) trait JvpRegistration {
    type Rule;
}

pub(crate) trait JvpRule<Op: Eager<I, P>, I, P> {
    fn apply(op: Op, inputs: I, params: P, frame: TransformFrame) -> Result<Op::Output>;
}

pub(crate) struct Independent;
pub(crate) struct NonDifferentiable;
pub(crate) struct Composite;
pub(crate) struct Linear;
pub(crate) struct Bilinear;
pub(crate) struct Custom;
pub(crate) struct Zero;

// Factories have no tensor inputs. Discontinuous and metadata-only operations
// keep the primal result without attaching a tangent.
impl<Op: Eager<(), P>, P> JvpRule<Op, (), P> for Independent {
    fn apply(op: Op, _: (), p: P, _: TransformFrame) -> Result<Op::Output> {
        op.eager((), p)
    }
}
impl<'a, Op, P, const N: usize> JvpRule<Op, [&'a Tensor; N], P> for Zero
where
    Op: Eager<[&'a Tensor; N], P>,
{
    fn apply(
        op: Op,
        xs: [&'a Tensor; N],
        p: P,
        _: TransformFrame,
    ) -> Result<<Op as Eager<[&'a Tensor; N], P>>::Output> {
        let mut xs = xs;
        for x in &mut xs {
            while let Some(f) = x.trace_frame() {
                x.check_operand(Some(f))?;
                *x = x.split_ad(f).0;
            }
        }
        op.eager(xs, p)
    }
}
impl<Op: Eager<I, P>, I, P> JvpRule<Op, I, P> for NonDifferentiable {
    fn apply(op: Op, _: I, _: P, _: TransformFrame) -> Result<Op::Output> {
        Err(Error::InvalidArgument {
            op: op.id().name(),
            reason: "cannot differentiate an exclusive update",
        })
    }
}
impl<Op: Eager<I, P>, I, P> JvpRule<Op, I, P> for Composite {
    fn apply(op: Op, x: I, p: P, _: TransformFrame) -> Result<Op::Output> {
        // Only audited decompositions can run with traced inputs.
        op.eager(x, p)
    }
}

#[cold]
pub(crate) fn dispatch<Op, I, P>(op: Op, inputs: I, params: P) -> Result<Op::Output>
where
    Op: Eager<I, P> + JvpRegistration,
    Op::Rule: JvpRule<Op, I, P>,
    I: PrimitiveInputs,
{
    let frame = Context::current().ok_or(Error::NoTransformScope)?;
    if inputs.check(Some(frame))? {
        Op::Rule::apply(op, inputs, params, frame)
    } else {
        // A closure may capture an outer tracer without using an inner input.
        Context::with_parent(|| dispatch(op, inputs, params))
    }
}
