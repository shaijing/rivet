//! Small pieces of the linear tape. An input occurrence is either inactive,
//! an identity edge, or one unary action. Coefficients are saved at emission.
use super::{Action, Primitive, index::IndexAction, invalid};
use crate::autograd::{
    graph::{Node, SavedTensor},
    rules,
};
use crate::{DType, Result, Shape, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum Fragment<R> {
    Add,
    Sub,
    Neg,
    Cast(DType, DType),
    Reshape(Shape),
    Permute(Vec<usize>),
    Index(IndexAction),
    IndexedAdd {
        index: Option<IndexAction>,
        select: bool,
    },
    EmptyIndex(Shape),
    // Coefficients named by primal position: rhs scales d_lhs and vice versa.
    Product {
        lhs: Option<R>,
        rhs: Option<R>,
    },
    Broadcast(Shape),
    SumAll {
        input: Shape,
    },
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
            Self::Sub if i == 0 => return Ok(None),
            Self::Sub | Self::Neg => Action::Neg,
            Self::Cast(from, to) => Action::Cast(*from, *to),
            Self::Reshape(_) => Action::Reshape(output.clone()),
            Self::Permute(axes) => Action::Permute(axes.clone()),
            Self::Index(index) => Action::Index(index.clone()),
            Self::IndexedAdd { .. } if i == 0 => return Ok(None),
            Self::IndexedAdd { index, .. } => Action::Index(
                index
                    .clone()
                    .ok_or_else(|| invalid("indexed_add", i, "missing source indices"))?,
            ),
            Self::EmptyIndex(_) => {
                return Err(invalid(
                    "empty_selection",
                    i,
                    "empty selection has no active action",
                ));
            }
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
        spec: &super::TensorSpec,
        active: [bool; 2],
    ) -> Result<Option<Self>> {
        let input = &spec.shape;
        Ok(Some(match op {
            Primitive::Cast(dtype) => Self::Cast(spec.dtype, *dtype),
            Primitive::Add => Self::Add,
            Primitive::Sub => Self::Sub,
            Primitive::Neg => Self::Neg,
            Primitive::Reshape(_) => Self::Reshape(input.clone()),
            Primitive::Permute(axes) => Self::Permute(axes.clone()),
            Primitive::Index(index) => Self::Index(index.clone()),
            Primitive::IndexedAdd(index) => Self::IndexedAdd {
                index: active[1].then(|| index.clone()),
                select: index.select(),
            },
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
            Self::Sub => ("sub", 0),
            Self::Neg => ("neg", 0),
            Self::Cast(..) => ("cast", 0),
            Self::Reshape(_) => ("reshape", 0),
            Self::Permute(_) => ("permute", 0),
            Self::Index(index) => (index.name(), index.bytes()),
            Self::IndexedAdd { index, select } => (
                if *select { "index_add" } else { "scatter_add" },
                index.as_ref().map_or(0, IndexAction::bytes),
            ),
            Self::EmptyIndex(_) => ("empty_selection", 0),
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
            Self::EmptyIndex(s) => {
                return Tensor::zeros(if reverse { s } else { output }, d.dtype(), d.device());
            }
            Self::Reshape(s) | Self::Broadcast(s) | Self::SumAll { input: s } => s,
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
        let implicit =
            matches!(self, Self::Add | Self::Sub | Self::Product { .. }) && input != output;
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
