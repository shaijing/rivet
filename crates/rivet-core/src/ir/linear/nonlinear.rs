//! Primal-side expressions for diagonal linear maps. The builder only
//! receives primal values. Neither directions nor seeds can be captured.
use super::{Primitive, TensorSpec, invalid};
use crate::autograd::{LocalOp, UnaryRule};
use crate::cpu_backend::numerics::Unary;
use crate::{
    Result, Tensor,
    ops::trace::{Operand, Source, Trace},
};

pub(crate) fn unary_op(rule: &UnaryRule) -> Option<Primitive> {
    Some(match rule.forward()?.0 {
        LocalOp::Log1p => Primitive::Log1p,
        LocalOp::Expm1 => Primitive::Expm1,
        LocalOp::Numeric(Unary::Asin) => Primitive::Asin,
        LocalOp::Numeric(Unary::Acos) => Primitive::Acos,
        LocalOp::Numeric(Unary::Atan) => Primitive::Atan,
        LocalOp::Numeric(Unary::Sinh) => Primitive::Sinh,
        LocalOp::Numeric(Unary::Cosh) => Primitive::Cosh,
        LocalOp::Numeric(Unary::Asinh) => Primitive::Asinh,
        LocalOp::Numeric(Unary::Acosh) => Primitive::Acosh,
        LocalOp::Numeric(Unary::Atanh) => Primitive::Atanh,
        LocalOp::Numeric(Unary::Deg2Rad) => Primitive::Deg2Rad,
        LocalOp::Numeric(Unary::Rad2Deg) => Primitive::Rad2Deg,
        LocalOp::Numeric(Unary::Softplus) => Primitive::Softplus,
        LocalOp::Power(p) => Primitive::Powf(p),
        LocalOp::Exp => Primitive::Exp,
        LocalOp::Sqrt => Primitive::Sqrt,
        LocalOp::Numeric(Unary::Special(op)) => Primitive::Special(op),
        LocalOp::Numeric(Unary::Sin) => Primitive::Sin,
        LocalOp::Numeric(Unary::Cos) => Primitive::Cos,
        LocalOp::Numeric(Unary::Sigmoid) => Primitive::Sigmoid,
        LocalOp::Numeric(Unary::Tanh) => Primitive::Tanh,
        _ => return None,
    })
}

pub(crate) fn polar(angle: bool) -> Primitive {
    if angle {
        Primitive::Atan2
    } else {
        Primitive::Hypot
    }
}

pub(crate) fn coefficient<T: Trace>(
    trace: &mut T,
    op: &Primitive,
    position: usize,
    input: &TensorSpec,
) -> Result<T::Value> {
    if position >= op.arity() {
        return Err(invalid(op.name(), position, "invalid operand position"));
    }
    op.rule().family.coefficient(
        trace,
        Operand {
            op,
            position,
            input,
        },
    )
}

/// Eager reverse rules supply their own statically typed primal readers.
pub(crate) struct EvalTrace<'a, R> {
    pub input: &'a TensorSpec,
    pub read: R,
}

impl<R: Fn(Source) -> Result<Tensor>> Trace for EvalTrace<'_, R> {
    type Value = Tensor;

    fn read(&self, source: Source) -> Result<Tensor> {
        (self.read)(source)
    }

    fn bind(&mut self, op: Primitive, args: &[&Tensor]) -> Result<Tensor> {
        let result = op.execute(args)?;
        if args.is_empty() && self.input.device.is_cuda() {
            result.to_device(&self.input.device)
        } else {
            Ok(result)
        }
    }
}
