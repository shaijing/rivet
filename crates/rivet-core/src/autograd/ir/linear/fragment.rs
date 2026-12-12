//! Small pieces of the linear tape. An input occurrence is either inactive,
//! an identity edge, or one unary action. Coefficients are saved at emission.
use super::{Action, Primitive, invalid};
use crate::autograd::{
    graph::{Node, SavedTensor},
    rules,
};
use crate::{Result, Shape, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum Fragment<R> {
    Add,
    // Coefficients named by primal position: rhs scales d_lhs and vice versa.
    Product { lhs: Option<R>, rhs: Option<R> },
    Broadcast(Shape),
    SumAll { input: Shape },
    Reduce(Box<(Shape, Vec<usize>, bool)>),
}

impl<R: Clone> Fragment<R> {
    pub(crate) fn product(
        active: [bool; 2],
        alias: bool,
        mut save: impl FnMut(usize, Option<&R>) -> Result<R>,
    ) -> Result<Self> {
        let lhs = active[1].then(|| save(0, None)).transpose()?;
        let rhs = if !active[0] {
            None
        } else if alias && lhs.is_some() {
            lhs.clone()
        } else {
            Some(save(1, lhs.as_ref())?)
        };
        Ok(Self::Product { lhs, rhs })
    }

    pub(crate) fn sum(input: &Shape, axes: &[usize], keep: bool) -> Self {
        if !keep && axes.len() == input.rank() {
            Self::SumAll {
                input: input.clone(),
            }
        } else {
            Self::Reduce(Box::new((input.clone(), axes.to_vec(), keep)))
        }
    }

    pub(super) fn action(&self, i: usize, output: &Shape) -> Result<Option<Action<&R>>> {
        Ok(Some(match self {
            Self::Add => return Ok(None),
            Self::Product { lhs, rhs } => Action::Scale(
                if i == 0 { rhs } else { lhs }
                    .as_ref()
                    .ok_or_else(|| invalid("mul", i, "missing active coefficient"))?,
            ),
            Self::Broadcast(_) => Action::Broadcast(output.clone()),
            Self::SumAll { input } => Action::Sum((0..input.rank()).collect(), false),
            Self::Reduce(r) => Action::Sum(r.1.clone(), r.2),
        }))
    }
}

impl Fragment<usize> {
    pub(in crate::autograd::ir) fn stage(
        op: &Primitive,
        args: &[usize],
        input: &Shape,
        active: [bool; 2],
    ) -> Result<Option<Self>> {
        Ok(Some(match op {
            Primitive::Add => Self::Add,
            Primitive::Mul => Self::product(active, args[0] == args[1], |i, _| Ok(args[i]))?,
            Primitive::Sum(axes, keep) => Self::sum(input, axes, *keep),
            Primitive::Broadcast(_) => Self::Broadcast(input.clone()),
            _ => return Ok(None),
        }))
    }
}

pub(crate) type TapeFragment = Fragment<Arc<SavedTensor>>;

impl TapeFragment {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        match self {
            Self::Add => ("add", 0),
            Self::Product { lhs, rhs } => (
                "mul",
                crate::autograd::inspection::saved_bytes([lhs.as_deref(), rhs.as_deref()]),
            ),
            Self::SumAll { .. } => ("sum_all", 0),
            Self::Reduce(_) => ("sum", 0),
            Self::Broadcast(_) => ("broadcast_as", 0),
        }
    }

    // The eager interpreter consumes the same tape in either direction.
    // Addition is handled by the enclosing schedule, once per occurrence.
    pub(in crate::autograd) fn execute(
        &self,
        node: &Node,
        i: usize,
        d: &Tensor,
        output: &Shape,
        reverse: bool,
    ) -> Result<Tensor> {
        let input = match self {
            Self::Broadcast(s) | Self::SumAll { input: s } => s,
            Self::Reduce(r) => &r.0,
            _ => output,
        };
        let Some(action) = self.action(i, output)? else {
            return Ok(d.clone());
        };
        let mut result = d.clone();
        let mut run = |a: Action<&Arc<SavedTensor>>| -> Result<()> {
            result = if let Action::Scale(r) = a {
                let coef = rules::project_input(node, r, 1 - i)?;
                result.mul(&coef)?
            } else {
                a.primitive().execute(&[&result])?
            };
            Ok(())
        };
        if reverse {
            action.adjoint(input, output, run)?;
        } else {
            run(action)?;
        }
        Ok(result)
    }
}

// Inline a local fragment while transforming a larger SSA program. Use
// the same action table when other instructions still use legacy rules.
impl Fragment<usize> {
    pub(in crate::autograd::ir) fn expression(
        &self,
        values: &[super::super::Expr],
        input: &Shape,
        output: &Shape,
        i: usize,
        d: &super::super::Expr,
        reverse: bool,
    ) -> Result<super::super::Expr> {
        let mut value = d.clone();
        let implicit = matches!(self, Self::Add | Self::Product { .. }) && input != output;
        if implicit && !reverse {
            value = value.broadcast_as(output)?;
        }
        if let Some(action) = self.action(i, output)? {
            let mut emit = |term: Action<&usize>| -> Result<()> {
                value = match term {
                    Action::Scale(id) => value.mul(&values[*id])?,
                    _ => value.bind(term.primitive(), &[&value])?,
                };
                Ok(())
            };
            if reverse {
                action.adjoint(input, output, emit)?;
            } else {
                emit(action)?;
            }
        }
        if implicit && reverse {
            Action::<()>::Broadcast(output.clone()).adjoint(input, output, |a| {
                value = value.bind(a.primitive(), &[&value])?;
                Ok(())
            })?;
        }
        Ok(value)
    }
}
