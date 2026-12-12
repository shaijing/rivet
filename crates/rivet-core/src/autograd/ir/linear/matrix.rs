//! Promote vectors and make batch expansion explicit before contraction.
//! With equal batch prefixes on the direction and the result, the adjoint
//! only transposes the last two axes of the fixed operand.
use super::{Action, Draft, LinearOp, Primitive, ResidualId, TangentId, TensorSpec, invalid};
use crate::{Result, Shape};

#[derive(Clone, Copy, Debug)]
pub(super) struct Matrix {
    pub factor: ResidualId,
    pub left: bool,
    pub transposed: bool,
}
fn promote(shape: &Shape, left: bool) -> Shape {
    match *shape.dims() {
        [n] if left => [1, n].into(),
        [n] => [n, 1].into(),
        _ => shape.clone(),
    }
}

impl Matrix {
    pub fn operands<T>(&self, x: T, c: T) -> [T; 2] {
        if self.left { [c, x] } else { [x, c] }
    }
    pub fn transform(&self, s: &TensorSpec) -> Option<Primitive> {
        let rank = s.shape.rank();
        if rank == 1 {
            Some(Primitive::Reshape(promote(
                &s.shape,
                self.left != self.transposed,
            )))
        } else if self.transposed && rank >= 2 {
            let mut perm = (0..rank).collect::<Vec<_>>();
            perm.swap(rank - 1, rank - 2);
            Some(Primitive::Permute(perm))
        } else {
            None
        }
    }
    pub fn infer(&self, b: &Draft, x: &TensorSpec) -> Result<TensorSpec> {
        let c = b
            .residuals
            .get(self.factor.1)
            .filter(|_| self.factor.0 == b.arena)
            .ok_or_else(|| invalid("matmul", self.factor.1, "unknown residual"))?;
        let transformed = self.transform(c).map(|p| p.infer(&[c])).transpose()?;
        let out = Primitive::Matmul.infer(&self.operands(x, transformed.as_ref().unwrap_or(c)))?;
        let rank = x.shape.rank();
        if rank < 2
            || rank != out.shape.rank()
            || x.shape.dims()[..rank - 2] != out.shape.dims()[..rank - 2]
        {
            return Err(invalid("matmul", self.factor.1, "implicit batch expansion"));
        }
        Ok(out)
    }
}

impl Draft {
    pub(super) fn matrix(
        &mut self,
        d: TangentId,
        factor: ResidualId,
        left: bool,
        output: &Shape,
    ) -> Result<TangentId> {
        let s = self.spec(d, self.specs.len())?;
        let c = &self.residuals[factor.1];
        let result = Primitive::Matmul.infer(&if left { [c, s] } else { [s, c] })?;
        if &result.shape != output {
            return Err(invalid("matmul", factor.1, "invalid output shape"));
        }
        let target = promote(&s.shape, !left);
        let other = promote(&c.shape, left);
        let a = TensorSpec {
            shape: target.clone(),
            ..s.clone()
        };
        let b = TensorSpec {
            shape: other,
            ..c.clone()
        };
        let expanded = Primitive::Matmul.infer(&if left { [&b, &a] } else { [&a, &b] })?;
        let mut batch = expanded.shape.dims()[..expanded.shape.rank() - 2].to_vec();
        batch.extend_from_slice(&target.dims()[target.rank() - 2..]);
        let d = if s.shape.rank() == 1 {
            self.apply(Action::Reshape(target), d)?
        } else {
            d
        };
        let d = self.expand(d, &batch.into())?;
        let y = self.push(LinearOp::Matrix(
            Matrix {
                factor,
                left,
                transposed: false,
            },
            d,
        ))?;
        if expanded.shape != *output {
            self.apply(Action::Reshape(output.clone()), y)
        } else {
            Ok(y)
        }
    }
}

pub(in crate::autograd::ir) fn expression(
    input: &TensorSpec,
    factor: &super::super::Expr,
    left: bool,
    output: &Shape,
    direction: &super::super::Expr,
    reverse: bool,
) -> Result<super::super::Expr> {
    let mut b = Draft::new(std::slice::from_ref(input));
    let r = b.residual(factor.spec().clone());
    let root = b.matrix(b.input(0), r, left, output)?;
    let forward = b.finish(vec![root])?;
    let map = if reverse {
        super::transpose(&forward)?
    } else {
        forward
    };
    Ok(map
        .0
        .lowered
        .replay(&[factor.clone(), direction.clone()])?
        .remove(0))
}
