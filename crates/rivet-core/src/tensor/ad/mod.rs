//! Forward differentiation and transposition of linearized tensor programs.

use crate::tensor::{
    TensorRepr,
    ops::Eager,
    tracer::{TraceValue, Tracer},
};
use crate::{Error, Result, Tensor, TransformContext as Context, TransformFrame};

mod api;
pub(crate) mod control;
mod dense;
pub use crate::tensor::ad::dense::{DerivativeTree, hessian, jacfwd, jacrev};
mod jet;
pub(super) use crate::tensor::ad::jet::JetTracer;
pub(crate) use crate::tensor::ad::jet::{JetRule, Recurrence};
pub use crate::tensor::ad::jet::{
    JetSpec, JetTerms, jet, jet_indexed, jet_sparse, jet_with_options,
};
mod linear;
mod rules;

pub use crate::tensor::ad::api::{
    DiffValue, LinearMap, Pullback, grad, jvp, linearize, value_and_grad, vjp,
};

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
        Ok(Self::from_trace(
            frame,
            self.spec().clone(),
            TraceValue::Ad(self, tangent),
        ))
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
impl<Op: crate::backend::dispatch::Execute<(), P>, P> PrimalRule<Op, (), P> for Independent {
    fn primal(op: Op, _: (), p: P) -> Result<Op::Output> {
        op.execute((), p)
    }
}
impl<'a, Op, P, const N: usize> PrimalRule<Op, [&'a Tensor; N], P> for Zero
where
    Op: super::transform::Stage<[&'a Tensor; N], P>
        + super::batch::BatchRule<[&'a Tensor; N], P>
        + crate::backend::dispatch::Execute<[&'a Tensor; N], P>,
{
    fn primal(
        op: Op,
        xs: [&'a Tensor; N],
        p: P,
    ) -> Result<<Op as Eager<[&'a Tensor; N], P>>::Output> {
        // Strip only the current AD layer. An enclosing staging transform
        // still needs the primal operation, even when the derivative is zero.
        let frame = Context::current().ok_or(Error::NoTransformScope)?;
        let mut xs = xs;
        let mut local = false;
        for x in &xs {
            local |= x.check_operand(Some(frame))?;
        }
        if local && frame.kind == crate::TransformKind::Vmap {
            return op.apply_batch(xs, p);
        }
        if (local || Context::is_region()) && Context::has_builder() {
            return op.stage(xs, p, frame);
        }
        for x in &mut xs {
            *x = x.primal()?;
        }
        if xs.iter().any(|x| x.is_tracer()) {
            return Context::with_parent(|| Self::primal(op, xs, p));
        }
        op.execute(xs, p)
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
