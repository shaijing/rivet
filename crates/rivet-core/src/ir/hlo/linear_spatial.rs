//! Standard StableHLO implementations of structured matrix and image operations.

use crate::OpId::*;
use crate::ir::hlo::*;
use crate::{MatrixSide, TriangularOptions};

mod solve;
mod spatial;

impl LoweringCall<'_, '_> {
    pub(crate) fn structured(self) -> Result<()> {
        let d = self.specs[self.step.inputs[0]].dtype;
        let out = self.types[self.step.results.start];
        let shape = |i: usize| self.shapes[self.step.inputs[i]].as_slice();
        let x = self.args[0];
        let b = &mut *self.b;
        let result = match self.step.params {
            OpParams::Equation(ref eq) => {
                let inputs = self
                    .step
                    .inputs
                    .iter()
                    .map(|&i| self.specs[i].dims())
                    .collect::<Vec<_>>();
                b.einsum(eq, &inputs, &self.args, d)?
            }
            OpParams::Correction { dim, correction } => {
                let axis = crate::tensor::resolve_axis(dim, shape(0).len())?;
                b.covariance(x, shape(0), axis, correction, out, d)?
            }
            OpParams::None => b.eliminate(
                self.step.op,
                &self.args,
                shape(0)[0],
                self.shapes[self.step.results.start]
                    .get(1)
                    .copied()
                    .unwrap_or(1),
                out,
                d,
            )?,
            OpParams::RankUpdate { .. } | OpParams::GramUpdate { .. } => {
                let (alpha, beta, upper, t) = match self.step.params {
                    OpParams::RankUpdate { alpha, beta, upper } => (alpha, beta, upper, false),
                    OpParams::GramUpdate {
                        alpha,
                        beta,
                        upper,
                        transpose,
                    } => (alpha, beta, upper, transpose),
                    _ => unreachable!(),
                };
                let base = b.scaled(x, d, beta);
                let sum = if alpha == 0. || shape(1).contains(&0) {
                    base
                } else {
                    let axis = if shape(1).len() == 1 {
                        vec![]
                    } else {
                        vec![i64::from(!t)]
                    };
                    let y = self.args[1];
                    let z = self.args.get(2).copied().unwrap_or(y);
                    let mut v = b.contract(y, z, out, 0, axis.clone(), axis);
                    if self.args.len() == 3 {
                        let vt = emit!(b, TransposeOp, v, out, vec![1, 0]);
                        v = emit!(b, AddOp, v, vt, out);
                    }
                    let scaled = b.scaled(v, d, alpha);
                    emit!(b, AddOp, scaled, base, out)
                };
                b.triangle_matrix(
                    sum,
                    shape(0),
                    d,
                    TriangularOptions {
                        upper,
                        ..Default::default()
                    },
                    true,
                )?
            }
            _ => {
                let (options, symmetric) = match self.step.params {
                    OpParams::Triangular { options } => (options, false),
                    OpParams::Upper { upper } => (
                        TriangularOptions {
                            upper,
                            ..Default::default()
                        },
                        true,
                    ),
                    OpParams::Symmetric { upper, side } => (
                        TriangularOptions {
                            upper,
                            side,
                            ..Default::default()
                        },
                        true,
                    ),
                    _ => return Err(invalid("expected structured matrix options")),
                };
                let a = b.triangle_matrix(x, shape(0), d, options, symmetric)?;
                let y = self.args[1];
                if options.side == MatrixSide::Right {
                    b.contract(y, a, out, 0, vec![1], vec![0])
                } else {
                    b.contract(a, y, out, 0, vec![1], vec![0])
                }
            }
        };
        self.finish(result, None)
    }
}

impl Lower<'_> {
    fn triangle_matrix(
        &mut self,
        x: Value,
        shape: &[i64],
        d: DType,
        o: TriangularOptions,
        symmetric: bool,
    ) -> Result<Value> {
        let ty = x.get_type(self.ctx);
        let it = tensor(self.ctx, shape, ElementType::I64);
        let i = emit!(self, IotaOp, it, 0);
        let j = emit!(self, IotaOp, it, 1);
        let keep = self.cmp(i, j, DType::I64, if o.upper { Dir::Le } else { Dir::Ge })?;
        let other = if symmetric {
            emit!(self, TransposeOp, x, ty, vec![1, 0])
        } else {
            self.splat(ty, 0)
        };
        let mut a = emit!(self, SelectOp, keep, x, other, ty);
        if o.unit_diagonal {
            let diag = self.cmp(i, j, DType::I64, Dir::Eq)?;
            let one = self.number(ty, d, 1.);
            a = emit!(self, SelectOp, diag, one, a, ty);
        }
        Ok(if o.transpose {
            emit!(self, TransposeOp, a, ty, vec![1, 0])
        } else {
            a
        })
    }

    fn covariance(
        &mut self,
        x: Value,
        shape: &[i64],
        axis: usize,
        correction: usize,
        out: TypeHandle,
        d: DType,
    ) -> Result<Value> {
        if shape.contains(&0) {
            return Ok(self.splat(out, 0));
        }
        let n = shape[axis];
        let mut perm = (0..shape.len()).filter(|&i| i != axis).collect::<Vec<_>>();
        perm.push(axis);
        let dims = perm.iter().map(|&i| shape[i]).collect::<Vec<_>>();
        let ty = tensor(self.ctx, &dims, ElementType::F64);
        let x = self.wide(x, shape);
        let x = emit!(self, TransposeOp, x, ty, perm);
        // Shift by the first observation to retain deviations at large offsets.
        let last = dims.len() - 1;
        let mut end = dims.clone();
        end[last] = 1;
        let orig_ty = tensor(self.ctx, &end, ElementType::F64);
        let origin = emit!(
            self,
            SliceOp,
            x,
            orig_ty,
            vec![0; dims.len()],
            end.iter().map(|&v| v as u64).collect(),
            vec![1; dims.len()]
        );
        let origin = self.broadcast(origin, &end, &dims, DType::F64)?;
        let shifted = emit!(self, SubtractOp, x, origin, ty);
        let sum = self.reduce(shifted, &dims, DType::F64, &[last], Sum)?;
        let mean_ty = sum.get_type(self.ctx);
        let width = self.number(mean_ty, DType::F64, n as f64);
        let mean = emit!(self, DivideOp, sum, width, mean_ty);
        let mean = self.expand_group(mean, &[last], &dims, ty);
        let centered = emit!(self, SubtractOp, shifted, mean, ty);
        let mut result = dims[..last].to_vec();
        if last > 0 {
            result.push(dims[last - 1]);
        }
        let rt = tensor(self.ctx, &result, ElementType::F64);
        let dot = self.contract(
            centered,
            centered,
            rt,
            last.saturating_sub(1),
            vec![last as i64],
            vec![last as i64],
        );
        let denom = self.number(rt, DType::F64, n as f64 - correction as f64);
        let v = emit!(self, DivideOp, dot, denom, rt);
        Ok(self.cast(v, DType::F64, d, out))
    }

    // Collapse repeated labels into strided diagonals, then contract operands
    // pairwise. A label still used by another operand stays as a batch axis.
    fn einsum(&mut self, eq: &str, inputs: &[&[usize]], args: &[Value], d: DType) -> Result<Value> {
        let mut labels = Vec::new();
        let (output, sizes) = crate::tensor::ops::contractions::parse_labels(
            eq,
            inputs,
            |s| *s,
            |_, l| {
                labels.push(l);
                Ok(())
            },
        )?;
        let shape = |keys: &[usize]| keys.iter().map(|i| sizes[i] as i64).collect::<Vec<_>>();
        // Eliminate labels unique to one operand before a possible outer
        // product, e.g. "i,j->" needs two reductions and one scalar multiply.
        let unique: Vec<_> = sizes
            .keys()
            .filter(|k| !output.contains(k) && labels.iter().filter(|l| l.contains(k)).count() == 1)
            .copied()
            .collect();
        let mut items = Vec::new();
        for ((&input, sub), &v) in inputs.iter().zip(labels).zip(args) {
            let mut keys = vec![];
            let mut strides = vec![];
            let layout = crate::Layout::contiguous(input);
            for (i, k) in sub.into_iter().enumerate() {
                let j = keys.iter().position(|&l| l == k).unwrap_or_else(|| {
                    keys.push(k);
                    strides.push(0);
                    keys.len() - 1
                });
                if input[i] != 1 {
                    strides[j] += layout.stride()[i];
                }
            }
            let dims = keys.iter().map(|i| sizes[i]).collect::<Vec<_>>();
            let layout = crate::Layout::new(dims.into(), strides, 0)?;
            let value = self.view(v, input.iter().product(), layout.as_ref(), &shape(&keys), d)?;
            let axes = keys
                .iter()
                .enumerate()
                .filter_map(|(i, k)| unique.contains(k).then_some(i))
                .collect::<Vec<_>>();
            let value = self.reduce(value, &shape(&keys), d, &axes, Sum)?;
            keys.retain(|k| !unique.contains(k));
            items.push((keys, value));
        }
        items.reverse();
        let (mut left, mut v) = items.pop().ok_or_else(|| invalid("empty einsum"))?;
        while let Some((right, r)) = items.pop() {
            let mut batch = vec![];
            let mut lc = vec![];
            let mut rc = vec![];
            for (i, k) in left.iter().enumerate() {
                if let Some(j) = right.iter().position(|l| k == l) {
                    if output.contains(k) || items.iter().any(|(sub, _)| sub.contains(k)) {
                        batch.push((i as i64, j as i64, *k));
                    } else {
                        lc.push(i as i64);
                        rc.push(j as i64);
                    }
                }
            }
            let mut keys = batch.iter().map(|v| v.2).collect::<Vec<_>>();
            keys.extend(left.iter().filter(|k| !right.contains(k)));
            keys.extend(right.iter().filter(|k| !left.contains(k)));
            let ty = tensor(self.ctx, &shape(&keys), element(d));
            let dims = DotDimensionNumbersAttr {
                lhs_batching_dimensions: batch.iter().map(|v| v.0).collect(),
                rhs_batching_dimensions: batch.iter().map(|v| v.1).collect(),
                lhs_contracting_dimensions: lc,
                rhs_contracting_dimensions: rc,
            };
            v = emit!(self, DotGeneralOp, v, r, ty, dims);
            left = keys;
        }
        if left != output {
            let perm = output
                .iter()
                .map(|k| {
                    left.iter()
                        .position(|l| l == k)
                        .ok_or_else(|| invalid("missing einsum output label"))
                })
                .collect::<Result<Vec<_>>>()?;
            let ty = tensor(self.ctx, &shape(&output), element(d));
            v = emit!(self, TransposeOp, v, ty, perm);
        }
        Ok(v)
    }
}
