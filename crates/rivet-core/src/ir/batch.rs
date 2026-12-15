//! Rewrite one logical batch dimension into ordinary tensor primitives.
//! A previous vmap's dimensions are part of the lane shape on the next pass.
use super::{Expr, Primitive, Program, TensorSpec, make_ir};
use crate::autograd::VmapRandomness;
use crate::{Error, Result, Shape};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument { op: "vmap", reason }
}

fn physical_axis(axis: isize, rank: usize) -> Result<usize> {
    if axis < 0 {
        rank.checked_sub(axis.unsigned_abs())
    } else {
        let index = axis as usize;
        (index < rank).then_some(index)
    }
    .ok_or(Error::InvalidAxis { axis, rank })
}

fn axes(axes: &[Option<isize>], count: usize) -> Result<impl Iterator<Item = Option<isize>> + '_> {
    if axes.len() != 1 && axes.len() != count {
        return Err(invalid(
            "expected one axis per value or a single shared axis",
        ));
    }
    Ok(axes.iter().copied().cycle().take(count))
}

fn leading(size: usize, shape: &Shape) -> Vec<usize> {
    let mut dims = Vec::with_capacity(shape.rank() + 1);
    dims.push(size);
    dims.extend_from_slice(shape.dims());
    dims
}

impl TensorSpec {
    /// Remove the mapped physical axes for tracing a logical lane. The
    /// returned size can be passed to Program::vmap with the same axes.
    /// Shared arguments keep their full shape. No sample data is needed.
    pub fn vmap_lanes(inputs: &[Self], in_axes: &[Option<isize>]) -> Result<(usize, Vec<Self>)> {
        let mut batch = None;
        let mut lanes = Vec::with_capacity(inputs.len());
        for (spec, axis) in inputs.iter().zip(axes(in_axes, inputs.len())?) {
            let Some(axis) = axis else {
                lanes.push(spec.clone());
                continue;
            };
            let dim = physical_axis(axis, spec.shape.rank())?;
            let mut dims = spec.shape.dims().to_vec();
            let size = dims.remove(dim);
            if batch.replace(size).is_some_and(|b| b != size) {
                return Err(invalid("all mapped dimensions must have the same length"));
            }
            lanes.push(Self::new(dims, spec.dtype, spec.device.clone())?);
        }
        Ok((
            batch.ok_or_else(|| invalid("expected at least one mapped input"))?,
            lanes,
        ))
    }
}

// Only mapped values have a leading physical batch axis. In particular,
// shared parameters remain shared for a whole chain of unmapped operators.
struct Value {
    expr: Expr,
    mapped: bool,
}

impl Value {
    fn input(expr: &Expr, axis: Option<usize>) -> Result<Self> {
        let expr = match axis {
            None | Some(0) => expr.clone(),
            Some(dim) => {
                let mut order = (0..expr.spec().shape.rank()).collect::<Vec<_>>();
                order[..=dim].rotate_right(1);
                expr.permute(&order)?
            }
        };
        Ok(Self {
            expr,
            mapped: axis.is_some(),
        })
    }

    fn output(&self, size: usize, axis: Option<isize>) -> Result<Expr> {
        let Some(axis) = axis else {
            if self.mapped {
                return Err(invalid("out_axes=None requires an unmapped result"));
            }
            return Ok(self.expr.clone());
        };
        let shape = &self.expr.spec().shape;
        let dim = physical_axis(axis, shape.rank() + usize::from(!self.mapped))?;
        let result = if self.mapped {
            self.expr.clone()
        } else {
            self.expr.broadcast_as(leading(size, shape))?
        };
        if dim == 0 {
            return Ok(result);
        }
        let mut order = (0..result.spec().shape.rank()).collect::<Vec<_>>();
        order[..=dim].rotate_left(1);
        result.permute(&order)
    }

    fn lane(&self) -> &[usize] {
        &self.expr.spec().shape.dims()[usize::from(self.mapped)..]
    }

    // Right-aligned broadcasting must never align a mapped scalar (B,)
    // with the last feature of a vector (B, D), even when B happens to be D.
    fn align(&self, rank: usize) -> Result<Expr> {
        let lane = self.lane();
        if !self.mapped || lane.len() == rank {
            return Ok(self.expr.clone());
        }
        let mut dims = vec![1; rank + 1];
        dims[0] = self.expr.spec().shape.dims()[0];
        dims[rank + 1 - lane.len()..].copy_from_slice(lane);
        self.expr.reshape(dims)
    }

    fn matrix(&self, rank: usize, left: bool) -> Result<Expr> {
        let [k] = self.lane() else {
            return self.align(rank);
        };
        // Promote a lane vector before broadcasting the matrix prefixes.
        // Otherwise the new batch dimension becomes a contraction axis.
        let mut dims = if self.mapped {
            let mut dims = vec![1; rank + 1];
            dims[0] = self.expr.spec().shape.dims()[0];
            dims
        } else {
            vec![1; 2]
        };
        let axis = dims.len() - if left { 1 } else { 2 };
        dims[axis] = *k;
        self.expr.reshape(dims)
    }

    fn matmul(&self, rhs: &Self, size: usize, output: &Shape) -> Result<Expr> {
        let l = self.lane().len();
        let r = rhs.lane().len();
        // A batch of row vectors times a shared matrix is a single GEMM.
        if self.mapped && l == 1 && !rhs.mapped && r <= 2 {
            return self.expr.matmul(&rhs.expr);
        }
        let rank = l.max(r).max(2);
        let value = self.matrix(rank, true)?.matmul(&rhs.matrix(rank, false)?)?;
        if l == 1 || r == 1 {
            value.reshape(leading(size, output))
        } else {
            Ok(value)
        }
    }
}

impl Program {
    /// Insert a mapped axis into each selected input and rewrite the program
    /// to operate on the whole batch. Axis indices refer to physical tensors
    /// after insertion. A single axis specification applies to all leaves.
    ///
    /// An unmapped input is shared. An unmapped result may stay shared with
    /// `None` or broadcast along a requested output axis. A mapped result
    /// must retain its batch axis. A size of zero requires no prototype data.
    pub fn vmap(
        &self,
        size: usize,
        in_axes: &[Option<isize>],
        out_axes: &[Option<isize>],
    ) -> Result<Self> {
        self.vmap_with_randomness(size, in_axes, out_axes, VmapRandomness::Error)
    }

    /// Like [Self::vmap], with an explicit policy for keyed draws.
    /// Same shares each draw, Different folds in the new leading axis
    /// before any existing child stream IDs. Error rejects random programs.
    pub fn vmap_with_randomness(
        &self,
        size: usize,
        in_axes: &[Option<isize>],
        out_axes: &[Option<isize>],
        randomness: VmapRandomness,
    ) -> Result<Self> {
        let mut outputs = axes(out_axes, self.body.outputs.len())?;
        self.map_values(size, in_axes, randomness, |v| {
            v.output(size, outputs.next().expect("validated output axes"))
        })
    }

    fn map_values(
        &self,
        size: usize,
        in_axes: &[Option<isize>],
        randomness: VmapRandomness,
        mut finish: impl FnMut(&Value) -> Result<Expr>,
    ) -> Result<Self> {
        let mut specs = Vec::with_capacity(self.body.inputs.len());
        let mut positions = Vec::with_capacity(self.body.inputs.len());
        for (spec, axis) in self
            .body
            .inputs
            .iter()
            .zip(axes(in_axes, self.body.inputs.len())?)
        {
            let dim = axis
                .map(|a| physical_axis(a, spec.shape.rank() + 1))
                .transpose()?;
            let mut shape = spec.shape.dims().to_vec();
            if let Some(index) = dim {
                shape.insert(index, size);
            }
            specs.push(TensorSpec::new(shape, spec.dtype, spec.device.clone())?);
            positions.push(dim);
        }
        make_ir(
            |inputs| {
                let anchor = inputs
                    .first()
                    .ok_or_else(|| invalid("expected at least one input"))?;
                let mut values = Vec::with_capacity(inputs.len() + self.body.steps.len());
                for (input, dim) in inputs.iter().zip(positions) {
                    values.push(Value::input(input, dim)?);
                }
                for group in self.groups() {
                    let step = &group[0];
                    if let (super::BatchingRule::Random, Primitive::Random(draw)) =
                        (step.op.rule().batching, &step.op)
                    {
                        let draw = match randomness {
                            VmapRandomness::Error => {
                                return Err(invalid(
                                    "random operation inside vmap with randomness='error'",
                                ));
                            }
                            VmapRandomness::Same => draw.clone(),
                            VmapRandomness::Different => draw.batched(size)?,
                        };
                        values.push(Value {
                            expr: anchor.bind(Primitive::Random(draw), &[])?,
                            mapped: randomness == VmapRandomness::Different,
                        });
                        continue;
                    }
                    let mut mapped = step.args.iter().any(|&id| values[id].mapped);
                    // A key inside a closed region can introduce a lane axis
                    // even if none of the region operands carries one.
                    if !mapped && randomness != VmapRandomness::Same && step.op.has_random() {
                        if randomness == VmapRandomness::Error {
                            return Err(invalid(
                                "random operation inside vmap with randomness='error'",
                            ));
                        }
                        mapped = true;
                    }
                    if group.len() > 1 {
                        let args = step
                            .args
                            .iter()
                            .map(|&id| values[id].output(size, mapped.then_some(0)))
                            .collect::<Result<Vec<_>>>()?;
                        let mut ops = vec![];
                        for s in group {
                            let mut op = s.op.clone();
                            if mapped && let Primitive::Loop(l) = &mut op {
                                l.map_axis(randomness, step.op.has_random())?;
                            }
                            ops.push(op)
                        }
                        let refs = args.iter().collect::<Vec<_>>();
                        values.extend(
                            anchor
                                .bind_many(&ops, &refs)?
                                .into_iter()
                                .map(|expr| Value { expr, mapped }),
                        );
                        continue;
                    }
                    let expr = if mapped {
                        let x = &values[step.args[0]];
                        let shape = &step.spec.shape;
                        use super::BatchingRule as B;
                        use Primitive::*;
                        match (step.op.rule().batching, &step.op) {
                            (B::Factor, _) => anchor.bind(
                                step.op.clone(),
                                &[
                                    &x.output(size, Some(0))?,
                                    &values[step.args[1]].output(size, Some(0))?,
                                ],
                            )?,
                            (B::Loop, Loop(l)) => {
                                let mut l = l.clone();
                                l.map_axis(randomness, step.op.has_random())?;
                                let args = step
                                    .args
                                    .iter()
                                    .map(|&i| values[i].output(size, Some(0)))
                                    .collect::<Result<Vec<_>>>()?;
                                anchor.bind(Loop(l), &args.iter().collect::<Vec<_>>())?
                            }
                            (B::Guard, LoopGuard) => anchor.bind(
                                LoopGuard,
                                &[
                                    &x.output(size, Some(0))?,
                                    &values[step.args[1]].output(size, Some(0))?,
                                ],
                            )?,
                            (B::Custom, Custom(c)) => {
                                let args = step
                                    .args
                                    .iter()
                                    .map(|&i| values[i].output(size, Some(0)))
                                    .collect::<Result<Vec<_>>>()?;
                                anchor.bind(
                                    Custom(c.batched(size)?),
                                    &args.iter().collect::<Vec<_>>(),
                                )?
                            }
                            (B::Checkpoint, Remat(p)) => {
                                x.output(size, Some(0))?
                                    .checkpoint(&p.vmap_with_randomness(
                                        size,
                                        &[Some(0)],
                                        &[Some(0)],
                                        randomness,
                                    )?)?
                            }
                            (B::Branch, Branch(b)) => {
                                let operands = step.args[1..]
                                    .iter()
                                    .map(|&id| &values[id])
                                    .collect::<Vec<_>>();
                                let (region, result_mapped) =
                                    b.map_result(size, x.mapped, &operands, randomness)?;
                                mapped = result_mapped;
                                // Lane selection must precede reduction of shared
                                // operand gradients, so broadcast outside the arms.
                                let select_lanes = region.rank > b.rank;
                                let mut args = vec![x.output(size, select_lanes.then_some(0))?];
                                for operand in operands {
                                    let axis = if select_lanes {
                                        Some(0)
                                    } else {
                                        operand.mapped.then_some(b.rank as isize)
                                    };
                                    args.push(operand.output(size, axis)?);
                                }
                                anchor.bind(Branch(region), &args.iter().collect::<Vec<_>>())?
                            }
                            (B::Select, WhereCond) => {
                                let mask = x.align(shape.rank())?;
                                let yes = values[step.args[1]].align(shape.rank())?;
                                let no = values[step.args[2]].align(shape.rank())?;
                                mask.where_cond(&yes, &no)?
                            }
                            (B::Binary, _) => {
                                let lhs = x.align(shape.rank())?;
                                let rhs = values[step.args[1]].align(shape.rank())?;
                                anchor.bind(step.op.clone(), &[&lhs, &rhs])?
                            }
                            (B::Index, Index(action)) => {
                                anchor.bind(Index(action.batched(size)?), &[&x.expr])?
                            }
                            (B::IndexedAdd, IndexedAdd(action)) => {
                                let base = x.output(size, Some(0))?;
                                let source = values[step.args[1]].output(size, Some(0))?;
                                anchor.bind(IndexedAdd(action.batched(size)?), &[&base, &source])?
                            }
                            (B::Matrix, _) => x.matmul(&values[step.args[1]], size, shape)?,
                            (B::Reduce, Min(axes, keep) | Max(axes, keep)) => {
                                let shifted = axes.iter().map(|&a| a + 1).collect::<Vec<_>>();
                                if matches!(step.op, Min(..)) {
                                    x.expr.min(&shifted, *keep)?
                                } else {
                                    x.expr.max(&shifted, *keep)?
                                }
                            }
                            (B::Reduce, Sum(axes, keep) | Mean(axes, keep)) => {
                                let shifted = axes.iter().map(|&a| a + 1).collect::<Vec<_>>();
                                if matches!(step.op, Sum(..)) {
                                    x.expr.sum(&shifted, *keep)?
                                } else {
                                    x.expr.mean(&shifted, *keep)?
                                }
                            }
                            (B::Reshape, _) => x.expr.reshape(leading(size, shape))?,
                            (B::Broadcast, _) => {
                                x.align(shape.rank())?.broadcast_as(leading(size, shape))?
                            }
                            (B::Permute, Permute(axes)) => {
                                let order = std::iter::once(0)
                                    .chain(axes.iter().map(|&a| a + 1))
                                    .collect::<Vec<_>>();
                                x.expr.permute(&order)?
                            }
                            (B::Unary, _) => anchor.bind(step.op.clone(), &[&x.expr])?,
                            _ => return Err(invalid("invalid batching rule")),
                        }
                    } else {
                        let args = step
                            .args
                            .iter()
                            .map(|&id| &values[id].expr)
                            .collect::<Vec<_>>();
                        anchor.bind(step.op.clone(), &args)?
                    };
                    values.push(Value { expr, mapped });
                }
                self.body
                    .outputs
                    .iter()
                    .map(|&id| finish(&values[id]))
                    .collect()
            },
            &specs,
        )
    }
}

impl super::Branch {
    fn map_result(
        &self,
        size: usize,
        selector_mapped: bool,
        operands: &[&Value],
        policy: VmapRandomness,
    ) -> Result<(Self, bool)> {
        if !selector_mapped {
            // Each region has one result. Keep the natural axis until all
            // arms have been traced, including any nested branches.
            // Keep the selector prefix on operands too. Transposition
            // makes each operand a result, even for a zero cotangent.
            let axes = operands
                .iter()
                .map(|v| v.mapped.then_some(self.rank as isize))
                .collect::<Vec<_>>();
            let mut arms = Vec::new();
            for arm in self.arms.iter() {
                let mut mapped = false;
                let p = arm.map_values(size, &axes, policy, |v| {
                    mapped = v.mapped;
                    Ok(v.expr.clone())
                })?;
                arms.push((p, mapped));
            }
            let mapped = arms.iter().any(|(_, m)| *m);
            if !mapped || self.rank == 0 {
                let aligned = arms
                    .into_iter()
                    .map(|(p, has_axis)| {
                        if !mapped || has_axis {
                            return Ok(p);
                        }
                        make_ir(
                            |xs| {
                                let y = p.replay(xs)?.remove(0);
                                Ok(vec![y.broadcast_as(leading(size, &y.spec().shape))?])
                            },
                            p.inputs(),
                        )
                    })
                    .collect::<Result<_>>()?;
                return Ok((self.derive(aligned)?, mapped));
            }
        }
        // A newly mapped selector, or an existing selector prefix under
        // a new mapped result, needs lane-wise selection and transposition.
        Ok((self.batched(size, policy)?, true))
    }
}

impl super::loops::Loop {
    fn map_axis(&mut self, randomness: VmapRandomness, random: bool) -> Result<()> {
        if self.info.batch_rank >= 64 {
            return Err(invalid("too many nested loop batch axes"));
        }
        if random {
            match randomness {
                VmapRandomness::Error => {
                    return Err(invalid(
                        "random operation inside vmap with randomness='error'",
                    ));
                }
                VmapRandomness::Different => self.info.streams |= 1 << self.info.batch_rank,
                VmapRandomness::Same => {}
            }
        }
        self.info.batch_rank += 1;
        Ok(())
    }
}
