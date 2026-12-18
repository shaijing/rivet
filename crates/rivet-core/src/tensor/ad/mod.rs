//! Forward differentiation and transposition of linearized tensor programs.
mod api;
mod dense;
pub use dense::{DerivativeTree, hessian, jacfwd, jacrev};
mod jet;
pub(super) use jet::JetTracer;
pub(crate) use jet::{JetRule, Recurrence};
pub use jet::{JetSpec, JetTerms, jet, jet_indexed, jet_sparse, jet_with_options};
mod linear;
mod rules;

use super::{
    Tensor_, TensorId, TensorRepr,
    ops::{Eager, PrimitiveInputs},
    tracer::{TraceValue, Tracer},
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
        if frame.is_none()
            || matches!(t.value, TraceValue::Unresolved(_))
            || !Context::contains(t.frame.id)
        {
            self.require_concrete()?;
        }
        Ok(frame == Some(t.frame))
    }

    fn split_ad(&self, frame: TransformFrame) -> (&Self, Tangent) {
        match &self.0.repr {
            TensorRepr::Tracer(Tracer {
                frame: f,
                value: TraceValue::Ad(x, dx),
            }) if *f == frame => (x, dx.clone()),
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
        Ok(Self::from_trace(frame, TraceValue::Ad(self, tangent)))
    }

    fn from_trace(frame: TransformFrame, value: TraceValue) -> Self {
        let tracer = Tracer { frame, value };
        Self(Arc::new(Tensor_ {
            id: TensorId::new(),
            spec: tracer.primal().spec().clone(),
            repr: TensorRepr::Tracer(tracer),
        }))
    }
}

pub(crate) trait JetRegistration {
    type Jet: jet::JetStrategy;
    const JET_KIND: crate::JetKind = <Self::Jet as jet::JetStrategy>::KIND;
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

// Share only primal behavior for rules without derivative arithmetic.
// Neither transform dispatches through the other.
trait PrimalRule<Op: Eager<I, P>, I, P> {
    fn primal(op: Op, inputs: I, params: P) -> Result<Op::Output>;
}

macro_rules! primal_rules {
    ($($name:ident),*) => { $(
        impl<Op: Eager<I, P>, I, P> JvpRule<Op,I,P> for $name
        where Self: PrimalRule<Op,I,P> {
            fn apply(op: Op, inputs: I, params: P, _: TransformFrame) -> Result<Op::Output> {
                Self::primal(op, inputs, params)
            }
        }
        impl<Op: Eager<I, P>, I, P> JetRule<Op,I,P> for $name
        where Self: PrimalRule<Op,I,P> {
            fn apply_jet(op: Op, inputs: I, params: P, _: TransformFrame, _: usize) -> Result<Op::Output> {
                Self::primal(op, inputs, params)
            }
        }
    )* };
}
primal_rules!(Independent, Zero, NonDifferentiable, Composite);

// Factories have no tensor inputs. Discontinuous and metadata-only operations
// keep the primal result without attaching a tangent.
impl<Op: Eager<(), P>, P> PrimalRule<Op, (), P> for Independent {
    fn primal(op: Op, _: (), p: P) -> Result<Op::Output> {
        op.eager((), p)
    }
}
impl<'a, Op, P, const N: usize> PrimalRule<Op, [&'a Tensor; N], P> for Zero
where
    Op: Eager<[&'a Tensor; N], P>,
{
    fn primal(
        op: Op,
        xs: [&'a Tensor; N],
        p: P,
    ) -> Result<<Op as Eager<[&'a Tensor; N], P>>::Output> {
        let mut xs = xs;
        for x in &mut xs {
            while let Some(f) = x.trace_frame() {
                x.check_operand(Some(f))?;
                *x = match &x.0.repr {
                    TensorRepr::Tracer(t) => t.primal(),
                    _ => unreachable!(),
                };
            }
        }
        op.eager(xs, p)
    }
}
impl<Op: Eager<I, P>, I, P> PrimalRule<Op, I, P> for NonDifferentiable {
    fn primal(op: Op, _: I, _: P) -> Result<Op::Output> {
        Err(Error::InvalidArgument {
            op: op.id().name(),
            reason: "cannot differentiate an exclusive update",
        })
    }
}
impl<Op: Eager<I, P>, I, P> PrimalRule<Op, I, P> for Composite {
    fn primal(op: Op, x: I, p: P) -> Result<Op::Output> {
        // Only audited decompositions can run with traced inputs.
        op.eager(x, p)
    }
}

#[cold]
pub(crate) fn dispatch<Op, I, P>(op: Op, inputs: I, params: P) -> Result<Op::Output>
where
    Op: Eager<I, P> + JvpRegistration + JetRegistration,
    Op::Jet: JetRule<Op, I, P>,
    Op::Rule: JvpRule<Op, I, P>,
    I: PrimitiveInputs,
{
    let frame = Context::current().ok_or(Error::NoTransformScope)?;
    if inputs.check(Some(frame))? {
        use crate::TransformKind::*;
        match frame.kind {
            Jet => Op::Jet::apply_jet(op, inputs, params, frame, Context::jet_order()),
            Jvp | Vjp => Op::Rule::apply(op, inputs, params, frame),
            Jit | Vmap => Err(invalid("no execution rule for this transform")),
        }
    } else {
        // A closure may capture an outer tracer without using an inner input.
        Context::with_parent(|| dispatch(op, inputs, params))
    }
}
