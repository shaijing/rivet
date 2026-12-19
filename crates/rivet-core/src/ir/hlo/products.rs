//! Contractions and scaled matrix updates. Broadcast only the batch axes.

use crate::OpId::*;
use crate::ir::hlo::*;

impl Lower<'_> {
    pub(super) fn contract(
        &mut self,
        a: Value,
        b: Value,
        ty: TypeHandle,
        batch: usize,
        left: Vec<i64>,
        right: Vec<i64>,
    ) -> Value {
        let dims = DotDimensionNumbersAttr {
            lhs_batching_dimensions: (0..batch as i64).collect(),
            rhs_batching_dimensions: (0..batch as i64).collect(),
            lhs_contracting_dimensions: left,
            rhs_contracting_dimensions: right,
        };
        emit!(self, DotGeneralOp, a, b, ty, dims)
    }
    pub(super) fn scaled(&mut self, x: Value, d: DType, factor: f64) -> Value {
        let ty = x.get_type(self.ctx);
        if factor == 1. {
            return x;
        }
        if factor == 0. {
            return self.splat(ty, 0);
        }
        let a = self.number(ty, d, factor);
        emit!(self, MultiplyOp, x, a, ty)
    }
    pub(super) fn product(
        &mut self,
        s: &Step,
        args: &[Value],
        shapes: &[Vec<i64>],
        d: DType,
        ty: TypeHandle,
    ) -> Result<Value> {
        let shape = |i: usize| shapes[s.inputs[i]].as_slice();
        let out = &shapes[s.results.start];
        let x = args[0];
        // Accumulate f32 products in f64, including the multiplication itself.
        if s.op == Dot && d.is_float() && d != DType::F64 {
            let a = self.wide(x, shape(0));
            let b = self.wide(args[1], shape(1));
            let scalar = tensor(self.ctx, &[], ElementType::F64);
            let sum = self.contract(a, b, scalar, 0, vec![0], vec![0]);
            return Ok(emit!(self, ConvertOp, sum, ty));
        }
        let (alpha, beta, transpose) = match &s.params {
            OpParams::Tensordot { left, right } => {
                let axes = |dims: &[isize], rank| {
                    dims.iter()
                        .map(|&i| Ok(crate::tensor::resolve_axis(i, rank)? as i64))
                        .collect::<Result<Vec<_>>>()
                };
                return Ok(self.contract(
                    x,
                    args[1],
                    ty,
                    0,
                    axes(left, shape(0).len())?,
                    axes(right, shape(1).len())?,
                ));
            }
            OpParams::Count(n) => {
                let r = shape(0).len();
                return Ok(self.contract(
                    x,
                    args[1],
                    ty,
                    0,
                    ((r - n) as i64..r as i64).collect(),
                    (0..*n as i64).collect(),
                ));
            }
            OpParams::MatrixCopy { transpose, alpha } => {
                let a = if *transpose {
                    emit!(self, TransposeOp, x, ty, vec![1, 0])
                } else {
                    x
                };
                return Ok(self.scaled(a, d, *alpha));
            }
            OpParams::Transpose(t) if s.op == Gram => {
                let axis = i64::from(!t);
                return Ok(self.contract(x, x, ty, 0, vec![axis], vec![axis]));
            }
            OpParams::Transpose(t) => (1., 0., *t),
            OpParams::BatchAddmv {
                alpha,
                beta,
                transpose,
            } => (*alpha, *beta, *transpose),
            OpParams::Coefficients { alpha, beta } => (*alpha, *beta, false),
            OpParams::None => (1., 0., false),
            _ => return Err(invalid("invalid contraction parameters")),
        };
        let i = args.len() - 2;
        let mut pair = [args[i], args[i + 1]];
        let a = shape(i);
        let b = shape(i + 1);
        // An empty contraction contributes nothing, even when alpha is NaN.
        if i == 1 && (alpha == 0. || a.contains(&0) || b.contains(&0)) {
            return Ok(self.scaled(x, d, beta));
        }
        let y = if s.op == Addr {
            self.contract(pair[0], pair[1], ty, 0, vec![], vec![])
        } else {
            let vector = matches!(s.op, Mv | BatchMv | BatchAddmv | Addmv);
            let rank_b = if vector { 1 } else { 2 };
            let batch = if s.op == Dot {
                0
            } else {
                (a.len() - 2).max(b.len() - rank_b)
            };
            let mut product_shape = out.clone();
            if s.op == Addbmm {
                let mut prefix = vec![1; batch];
                for src in [a, b] {
                    let prefix_len = src.len() - 2;
                    for (dst, &v) in prefix[batch - prefix_len..].iter_mut().zip(src) {
                        if v != 1 {
                            *dst = v;
                        }
                    }
                }
                product_shape.splice(0..0, prefix);
            }
            if batch > 0 {
                for (arg, (src, width)) in pair.iter_mut().zip([(a, 2), (b, rank_b)]) {
                    let target = [&product_shape[..batch], &src[src.len() - width..]].concat();
                    *arg = self.broadcast(*arg, src, &target, d)?;
                }
            }
            let product_ty = tensor(self.ctx, &product_shape, element(d));
            let k = batch as i64;
            let lhs = k + i64::from(s.op != Dot && !transpose);
            let product = self.contract(pair[0], pair[1], product_ty, batch, vec![lhs], vec![k]);
            if s.op == Addbmm && batch > 0 {
                self.reduce(
                    product,
                    &product_shape,
                    d,
                    &(0..batch).collect::<Vec<_>>(),
                    Sum,
                )?
            } else {
                product
            }
        };
        let y = self.scaled(y, d, alpha);
        if beta == 0. {
            return Ok(y);
        }
        let base = self.scaled(x, d, beta);
        Ok(emit!(self, AddOp, base, y, ty))
    }
}
