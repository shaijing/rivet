//! Scale before squaring so normalization remains defined when the
//! unscaled norm is larger than the largest representable value.

use crate::DType::F64;
use crate::OpId::*;
use crate::ir::hlo::*;

impl Lower<'_> {
    pub(super) fn wide(&mut self, x: Value, shape: &[i64]) -> Value {
        let ty = tensor(self.ctx, shape, ElementType::F64);
        if x.get_type(self.ctx) == ty {
            x
        } else {
            emit!(self, ConvertOp, x, ty)
        }
    }

    pub(super) fn feature_norm(
        &mut self,
        s: &Step,
        args: &[Value],
        shapes: &[Vec<i64>],
        out: TypeHandle,
    ) -> Result<Value> {
        let OpParams::FeatureNorm {
            bias_only,
            ref normalized_shape,
            eps,
        } = s.params
        else {
            return Err(invalid("expected feature norm options"));
        };
        if !eps.is_finite() || eps <= 0. {
            return Err(Error::InvalidArgument {
                op: s.op.name(),
                reason: "eps must be finite and positive",
            });
        }
        let shape = &shapes[s.inputs[0]];
        let first = shape.len() - normalized_shape.len();
        let axes = (first..shape.len()).collect::<Vec<_>>();
        let x = self.wide(args[0], shape);
        let ty = x.get_type(self.ctx);
        let abs = emit!(self, AbsOp, x, ty);
        let max = self.reduce(abs, shape, F64, &axes, Max)?;
        let group = max.get_type(self.ctx);
        // Round the scale down to a power of two. Exact rescaling preserves
        // small differences between neighbouring large floating point values.
        let bits = tensor(self.ctx, &shape[..first], ElementType::I64);
        let raw = emit!(self, BitcastConvertOp, max, bits);
        let exponent = self.splat(bits, 0x7ff0_0000_0000_0000);
        let raw = emit!(self, AndOp, raw, exponent, bits);
        let scale = emit!(self, BitcastConvertOp, raw, group);
        let root_eps = self.number(group, F64, eps.sqrt());
        let scale = emit!(self, MaximumOp, scale, root_eps, group);
        let full = self.expand_group(scale, &axes, shape, ty);
        let mut z = emit!(self, DivideOp, x, full, ty);
        let n = self.number(
            group,
            F64,
            normalized_shape.iter().product::<usize>() as f64,
        );
        if s.op == LayerNorm {
            let mut singleton = shape.clone();
            singleton[first..].fill(1);
            let single = tensor(self.ctx, &singleton, ElementType::F64);
            let origin = emit!(
                self,
                SliceOp,
                z,
                single,
                vec![0; shape.len()],
                singleton.iter().map(|&n| n as u64).collect(),
                vec![1; shape.len()]
            );
            let origin = self.broadcast(origin, &singleton, shape, F64)?;
            let shift = emit!(self, SubtractOp, z, origin, ty);
            let sum = self.reduce(shift, shape, F64, &axes, Sum)?;
            let mean = emit!(self, DivideOp, sum, n, group);
            let mean = self.expand_group(mean, &axes, shape, ty);
            z = emit!(self, SubtractOp, shift, mean, ty);
        }
        let square = emit!(self, MultiplyOp, z, z, ty);
        let sum = self.reduce(square, shape, F64, &axes, Sum)?;
        let moment = emit!(self, DivideOp, sum, n, group);
        // Divide twice instead of forming scale², which can overflow.
        let epsilon = self.number(group, F64, eps);
        let e = emit!(self, DivideOp, epsilon, scale, group);
        let sq = emit!(self, DivideOp, e, scale, group);
        let total = emit!(self, AddOp, moment, sq, group);
        let denom = emit!(self, SqrtOp, total, group);
        let zero = self.splat(group, 0);
        let empty = self.cmp(denom, zero, F64, Dir::Eq)?;
        let one = self.number(group, F64, 1.);
        let safe = emit!(self, SelectOp, empty, one, denom, group);
        let denom = self.expand_group(safe, &axes, shape, ty);
        let mut y = emit!(self, DivideOp, z, denom, ty);
        for (i, &arg) in args.iter().enumerate().skip(1) {
            let from = &shapes[s.inputs[i]];
            let v = self.wide(arg, from);
            let v = self.broadcast(v, from, shape, F64)?;
            y = if i == 1 && !bias_only {
                emit!(self, MultiplyOp, y, v, ty)
            } else {
                emit!(self, AddOp, y, v, ty)
            };
        }
        Ok(if out == ty {
            y
        } else {
            emit!(self, ConvertOp, y, out)
        })
    }

    fn vector(
        &mut self,
        x: Value,
        shape: &[i64],
        axis: usize,
        p: f64,
        epsilon: Option<f64>,
    ) -> Result<Value> {
        let ty = x.get_type(self.ctx);
        let abs = emit!(self, AbsOp, x, ty);
        let axes = &[axis];
        let zero = self.splat(ty, 0);
        if p == 0. {
            let nz = self.cmp(x, zero, F64, Dir::Ne)?;
            let hits = emit!(self, ConvertOp, nz, ty);
            return self.reduce(hits, shape, F64, axes, Sum);
        }
        let scale = self.reduce(abs, shape, F64, axes, Max)?;
        let t = scale.get_type(self.ctx);
        let full = self.expand_group(scale, axes, shape, ty);
        let normalized = emit!(self, DivideOp, x, full, ty);
        // Select before the second division so XLA cannot reassociate the
        // two divisors into an overflowing product for large finite lanes.
        let empty = self.cmp(full, zero, F64, Dir::Eq)?;
        let normalized = emit!(self, SelectOp, empty, zero, normalized, ty);
        let one = self.number(t, F64, 1.);
        let factor = if p.is_infinite() {
            one
        } else {
            let terms = if p == 2. {
                emit!(self, MultiplyOp, normalized, normalized, ty)
            } else {
                let a = emit!(self, AbsOp, normalized, ty);
                if p == 1. {
                    a
                } else {
                    let power = self.number(ty, F64, p);
                    emit!(self, PowerOp, a, power, ty)
                }
            };
            let sum = self.reduce(terms, shape, F64, axes, Sum)?;
            let root = if p == 2. {
                emit!(self, SqrtOp, sum, t)
            } else if p == 1. {
                sum
            } else {
                let exponent = self.number(t, F64, p.recip());
                emit!(self, PowerOp, sum, exponent, t)
            };
            let inf = self.number(t, F64, f64::INFINITY);
            let finite = self.cmp(scale, inf, F64, Dir::Lt)?;
            let group_zero = self.splat(t, 0);
            let positive = self.cmp(scale, group_zero, F64, Dir::Gt)?;
            let finite = emit!(self, AndOp, finite, positive, positive.get_type(self.ctx));
            emit!(self, SelectOp, finite, root, one, t)
        };
        let norm = emit!(self, MultiplyOp, scale, factor, t);
        if let Some(eps) = epsilon {
            let f = self.expand_group(factor, axes, shape, ty);
            let mut y = emit!(self, DivideOp, normalized, f, ty);
            if eps > 0. {
                let n = self.expand_group(norm, axes, shape, ty);
                let e = self.number(ty, F64, eps);
                let tiny = self.cmp(n, e, F64, Dir::Lt)?;
                let divisor = emit!(self, MaximumOp, n, e, ty);
                let clamped = emit!(self, DivideOp, x, divisor, ty);
                y = emit!(self, SelectOp, tiny, clamped, y, ty);
            }
            Ok(y)
        } else {
            let zero = self.splat(t, 0);
            let empty = self.cmp(scale, zero, F64, Dir::Eq)?;
            Ok(emit!(self, SelectOp, empty, zero, norm, t))
        }
    }

    pub(super) fn vector_op(
        &mut self,
        s: &Step,
        args: &[Value],
        specs: &[TensorSpec],
        shapes: &[Vec<i64>],
        out: TypeHandle,
    ) -> Result<Value> {
        let (dim, p, eps) = match s.params {
            OpParams::VectorNorm { dim, p, .. } => (dim, p, None),
            OpParams::Normalize { dim, p, eps } => (dim, p, Some(eps)),
            OpParams::CosineSimilarity { dim, eps } => (dim, 2., Some(eps)),
            _ => return Err(invalid("expected vector norm options")),
        };
        if p.is_nan() || p < 0. || p == 0. && eps.is_some() {
            return Err(Error::InvalidArgument {
                op: s.op.name(),
                reason: "invalid norm order",
            });
        }
        if eps.is_some_and(|e| e < 0. || !e.is_finite()) {
            return Err(Error::InvalidArgument {
                op: s.op.name(),
                reason: "eps must be finite and nonnegative",
            });
        }
        let a = &specs[s.inputs[0]];
        let common = if args.len() == 2 {
            a.shape
                .broadcast_shape_binary_op(&specs[s.inputs[1]].shape)?
        } else {
            a.shape.clone()
        };
        let shape = common.dims().iter().map(|&v| v as i64).collect::<Vec<_>>();
        let axis = crate::tensor::resolve_axis(dim, shape.len())?;
        if shape.contains(&0) {
            return Ok(self.splat(out, 0));
        }
        let mut lane = |i: usize| -> Result<Value> {
            let from = &shapes[s.inputs[i]];
            let v = self.wide(args[i], from);
            let x = self.broadcast(v, from, &shape, F64)?;
            self.vector(x, &shape, axis, p, eps)
        };
        let mut result = lane(0)?;
        if s.op == CosineSimilarity {
            let b = lane(1)?;
            let product = emit!(self, MultiplyOp, result, b, result.get_type(self.ctx));
            result = self.reduce(product, &shape, F64, &[axis], Sum)?;
        }
        let wide = tensor(self.ctx, &shapes[s.results.start], ElementType::F64);
        let y = emit!(self, ReshapeOp, result, wide);
        Ok(if out == wide {
            y
        } else {
            emit!(self, ConvertOp, y, out)
        })
    }
}
