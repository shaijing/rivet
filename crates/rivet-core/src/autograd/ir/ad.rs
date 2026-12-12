//! Differentiate the SSA program itself. The generated expressions contain
//! only ordinary primitives, so every resulting program can be transformed
//! again. A missing tangent or adjoint denotes the typed additive identity.
use super::{Expr, Instruction, Primitive, Program, make_ir};
use crate::{Error, Result, Shape};

type Slot = Option<Expr>;

fn accumulate(slot: &mut Slot, contribution: Expr) -> Result<()> {
    *slot = Some(match slot.take() {
        Some(previous) => previous.add(&contribution)?,
        None => contribution,
    });
    Ok(())
}

// Materialize a symbolic zero only at a public output. A broadcast scalar
// also avoids allocating storage proportional to an unused argument.
fn finish(slot: Slot, primal: &Expr) -> Result<Expr> {
    match slot {
        Some(value) => Ok(value),
        None => expand(&primal.scalar(0.)?, &primal.spec().shape),
    }
}

fn expand(value: &Expr, shape: &Shape) -> Result<Expr> {
    if &value.spec().shape == shape {
        Ok(value.clone())
    } else {
        value.broadcast_as(shape)
    }
}

// Transpose implicit broadcasting, including extra leading axes and 1 -> 0.
fn sum_to(value: &Expr, shape: &Shape) -> Result<Expr> {
    let actual = &value.spec().shape;
    if actual == shape {
        return Ok(value.clone());
    }
    if actual.elem_count() == 0 {
        return expand(&value.scalar(0.)?, shape);
    }
    let leading = actual.rank() - shape.rank();
    let axes = (0..actual.rank())
        .filter(|&i| i < leading || actual.dims()[i] != shape.dims()[i - leading])
        .collect::<Vec<_>>();
    value.sum(&axes, true)?.reshape(shape)
}

fn transpose_last(x: &Expr) -> Result<Expr> {
    let rank = x.spec().shape.rank();
    let mut axes = (0..rank).collect::<Vec<_>>();
    axes.swap(rank - 2, rank - 1);
    x.permute(&axes)
}

// Promote a vector on the left to a row and one on the right to a
// column. Restore the corresponding singleton output axes before the
// adjoint products, then unbroadcast *before* undoing vector promotion.
fn matmul_transpose(a: &Expr, b: &Expr, position: usize, seed: &Expr) -> Result<Expr> {
    let lhs = &a.spec().shape;
    let rhs = &b.spec().shape;
    let mut dims = seed.spec().shape.dims().to_vec();
    if rhs.rank() == 1 {
        dims.push(1);
    }
    if lhs.rank() == 1 {
        dims.insert(dims.len() - 1, 1);
    }
    let g = if lhs.rank() == 1 || rhs.rank() == 1 {
        seed.reshape(dims)?
    } else {
        seed.clone()
    };
    let (value, target, promoted) = if position == 0 {
        let bt = if rhs.rank() == 1 {
            b.reshape([1, rhs.dims()[0]])?
        } else {
            transpose_last(b)?
        };
        (g.matmul(&bt)?, lhs, [1, lhs.dims()[0]])
    } else {
        let at = if lhs.rank() == 1 {
            a.reshape([lhs.dims()[0], 1])?
        } else {
            transpose_last(a)?
        };
        (at.matmul(&g)?, rhs, [rhs.dims()[0], 1])
    };
    if target.rank() == 1 {
        sum_to(&value, &promoted.into())?.reshape(target)
    } else {
        sum_to(&value, target)
    }
}

fn reduction_transpose(
    seed: &Expr,
    input: &Shape,
    axes: &[usize],
    keep: bool,
    mean: bool,
) -> Result<Expr> {
    let mut compact = seed.clone();
    if mean {
        let count = axes.iter().map(|&i| input.dims()[i]).product::<usize>();
        if count != 1 {
            compact = seed.div(&seed.scalar(count as f64)?)?;
        }
    }
    if !keep {
        let mut shape = input.dims().to_vec();
        for &axis in axes {
            shape[axis] = 1;
        }
        compact = compact.reshape(shape)?;
    }
    expand(&compact, input)
}

// Each local map is linear in d. Elementwise multiplication by a slope
// is self-adjoint before restoring broadcast axes. Shape-changing maps
// and matrix products have separate primal and transposed actions.
fn local(
    step: &Instruction,
    values: &[Expr],
    y: &Expr,
    position: usize,
    d: &Expr,
    transpose: bool,
) -> Result<Slot> {
    use Primitive::*;
    let input = |i: usize| &values[step.args[i]];
    let x = input(0);
    let target = &input(position).spec().shape;
    let value = match &step.op {
        Constant(_) | Scalar(..) | StopGradient | Powf(0.) => return Ok(None),
        Sub if position == 1 => d.neg()?,
        Add | Mul | Sum(..) | Broadcast(_) => {
            let fragment = super::linear::fragment::Fragment::stage(
                &step.op,
                &step.args,
                &x.spec().shape,
                [position == 0, position == 1],
            )?
            .expect("direct primitive");
            return fragment
                .expression(values, target, &y.spec().shape, position, d, transpose)
                .map(Some);
        }
        Sub => d.clone(),
        Neg => d.neg()?,
        Div if position == 0 => d.div(input(1))?,
        Div => d.div(input(1))?.mul(y)?.neg()?,
        Pow if position == 0 => {
            let exponent = input(1);
            let power = x.pow(&exponent.sub(&exponent.scalar(1.)?)?)?;
            d.mul(exponent)?.mul(&power)?
        }
        Pow => d.mul(y)?.mul(&x.log()?)?,
        Powf(1.) => d.clone(),
        Powf(p) => d.mul(&x.scalar(*p)?)?.mul(&x.powf(*p - 1.)?)?,
        Sin => d.mul(&x.cos()?)?,
        Cos => d.mul(&x.sin()?)?.neg()?,
        Exp => d.mul(y)?,
        Log => d.div(x)?,
        Tanh => d.mul(&x.scalar(1.)?.sub(&y.square()?)?)?,
        Sqrt => d.mul(&x.scalar(0.5)?)?.div(y)?,
        Sigmoid => d.mul(y)?.mul(&x.scalar(1.)?.sub(y)?)?,
        Matmul => {
            let b = input(1);
            return if transpose {
                matmul_transpose(x, b, position, d)
            } else if position == 0 {
                d.matmul(b)
            } else {
                x.matmul(d)
            }
            .map(Some);
        }
        Mean(axes, keep) => {
            return if transpose {
                if target.elem_count() == 0 {
                    return Ok(None);
                }
                reduction_transpose(d, target, axes, *keep, true)
            } else {
                d.mean(axes, *keep)
            }
            .map(Some);
        }
        Reshape(shape) => return d.reshape(if transpose { target } else { shape }).map(Some),
        Permute(axes) => {
            if !transpose {
                return d.permute(axes).map(Some);
            }
            let mut inverse = vec![0; axes.len()];
            for (i, &axis) in axes.iter().enumerate() {
                inverse[axis] = i;
            }
            return d.permute(&inverse).map(Some);
        }
    };
    if transpose {
        sum_to(&value, target)
    } else {
        expand(&value, &y.spec().shape)
    }
    .map(Some)
}

impl Program {
    pub(super) fn replay_values(&self, inputs: &[Expr]) -> Result<Vec<Expr>> {
        let mut values = Vec::with_capacity(inputs.len() + self.steps.len());
        values.extend_from_slice(inputs);
        for step in &self.steps {
            let op = step.op.clone();
            let expr = match step.args.as_slice() {
                [] => inputs[0].bind(op, &[])?,
                [a] => inputs[0].bind(op, &[&values[*a]])?,
                [a, b] => inputs[0].bind(op, &[&values[*a], &values[*b]])?,
                ids => inputs[0].bind(op, &ids.iter().map(|&i| &values[i]).collect::<Vec<_>>())?,
            };
            values.push(expr);
        }
        Ok(values)
    }

    /// Return a program mapping (primals..., directions...) to
    /// (outputs..., output tangents...). Each primal operation runs once.
    pub fn jvp(&self) -> Result<Self> {
        self.jvp_active(&vec![true; self.inputs.len()])
    }

    pub(super) fn jvp_active(&self, active: &[bool]) -> Result<Self> {
        let n = self.inputs.len();
        if n == 0 {
            // Fully specialized programs have no input to anchor a new trace.
            let mut steps = self.steps.clone();
            let mut outputs = self.outputs.clone();
            for &id in &self.outputs {
                let spec = self.spec(id);
                let scalar = Primitive::Scalar(0., spec.dtype);
                let zero = steps.len();
                steps.push(Instruction {
                    spec: scalar.infer(&[])?,
                    op: scalar,
                    args: vec![],
                });
                if spec.shape.rank() > 0 {
                    steps.push(Instruction {
                        op: Primitive::Broadcast(spec.shape.clone()),
                        args: vec![zero],
                        spec: spec.clone(),
                    });
                }
                outputs.push(steps.len() - 1);
            }
            return Ok(Self::new(Vec::new(), steps, outputs));
        }
        let mut specs = self.inputs.clone();
        specs.extend(
            self.inputs
                .iter()
                .zip(active)
                .filter(|(_, a)| **a)
                .map(|(s, _)| s.clone()),
        );
        make_ir(
            |xs| {
                let values = self.replay_values(&xs[..n])?;
                let mut tangents = vec![None; values.len()];
                let mut directions = xs[n..].iter();
                for (slot, &live) in tangents.iter_mut().zip(active) {
                    if live {
                        *slot = Some(directions.next().expect("live tangent").clone());
                    }
                }
                for (i, step) in self.steps.iter().enumerate() {
                    let mut slot = None;
                    for (position, &id) in step.args.iter().enumerate() {
                        if let Some(d) = &tangents[id]
                            && let Some(term) =
                                local(step, &values, &values[n + i], position, d, false)?
                        {
                            accumulate(&mut slot, term)?;
                        }
                    }
                    tangents[n + i] = slot;
                }
                let mut result = Vec::with_capacity(2 * self.outputs.len());
                result.extend(self.outputs.iter().map(|&id| values[id].clone()));
                for &id in &self.outputs {
                    result.push(finish(tangents[id].clone(), &values[id])?);
                }
                Ok(result)
            },
            &specs,
        )
        .map(|program| program.pruned())
    }

    /// Return a program taking all primals followed by one cotangent per
    /// output, and returning one gradient per input in declaration order.
    pub fn vjp(&self) -> Result<Self> {
        self.transpose_program(false)
    }

    /// Differentiate a program with one rank-zero output in every input.
    pub fn grad(&self) -> Result<Self> {
        if self.outputs.len() != 1 || self.spec(self.outputs[0]).shape.rank() != 0 {
            return Err(Error::InvalidArgument {
                op: "grad",
                reason: "expected exactly one scalar program output",
            });
        }
        self.transpose_program(true)
    }

    fn transpose_program(&self, scalar: bool) -> Result<Self> {
        let n = self.inputs.len();
        let mut specs = self.inputs.clone();
        if !scalar {
            specs.extend(self.outputs.iter().map(|&id| self.spec(id).clone()));
        }
        if n == 0 {
            return Ok(Self::new(specs, Vec::new(), Vec::new()));
        }
        make_ir(
            |xs| {
                let values = self.replay_values(&xs[..n])?;
                let seeds = if scalar {
                    vec![values[self.outputs[0]].scalar(1.)?]
                } else {
                    xs[n..].to_vec()
                };
                reverse(&self.steps, &values, &self.outputs, &seeds, &values[..n])
            },
            &specs,
        )
        .map(|program| program.pruned())
    }
}

// Walk backwards until all requested operands have been reached. Keep
// adjoints at targets so repeated requests share the accumulated value.
fn reverse(
    steps: &[Instruction],
    values: &[Expr],
    roots: &[usize],
    seeds: &[Expr],
    targets: &[Expr],
) -> Result<Vec<Expr>> {
    let n = values.len() - steps.len();
    let mut depends = vec![false; values.len()];
    let mut requested = vec![false; values.len()];
    for target in targets {
        requested[target.id()] = true;
        depends[target.id()] = true;
    }
    for (i, step) in steps.iter().enumerate() {
        if !matches!(step.op, Primitive::StopGradient | Primitive::Powf(0.))
            && step.args.iter().any(|&id| depends[id])
        {
            depends[n + i] = true;
        }
    }
    let mut cotangents = vec![None; values.len()];
    for (&id, seed) in roots.iter().zip(seeds) {
        if depends[id] {
            accumulate(&mut cotangents[id], seed.clone())?;
        }
    }
    for (i, step) in steps.iter().enumerate().rev() {
        let id = n + i;
        let Some(g) = cotangents[id].take() else {
            continue;
        };
        for (pos, &arg) in step.args.iter().enumerate() {
            if depends[arg]
                && let Some(term) = local(step, values, &values[id], pos, &g, true)?
            {
                accumulate(&mut cotangents[arg], term)?;
            }
        }
        if requested[id] {
            cotangents[id] = Some(g);
        }
    }
    targets
        .iter()
        .map(|x| finish(cotangents[x.id()].clone(), x))
        .collect()
}

impl Expr {
    /// Differentiate this scalar expression inside its current trace.
    pub fn grad_wrt(&self, targets: &[Expr]) -> Result<Vec<Expr>> {
        if self.spec.shape.rank() != 0 {
            return Err(super::invalid("grad requires a scalar expression"));
        }
        if targets.iter().any(|t| !self.trace.ptr_eq(&t.trace)) {
            return Err(super::invalid(
                "gradient target belongs to a different trace",
            ));
        }
        let owner = self
            .trace
            .upgrade()
            .ok_or_else(|| super::invalid("gradient expression escaped its trace"))?;
        let steps = owner
            .lock()
            .map_err(|_| super::invalid("trace lock poisoned"))?
            .as_ref()
            .ok_or_else(|| super::invalid("trace closed"))?
            .clone();
        let values = self
            .inputs
            .iter()
            .chain(steps.iter().map(|s| &s.spec))
            .enumerate()
            .map(|(id, spec)| Self {
                trace: self.trace.clone(),
                inputs: self.inputs.clone(),
                id: super::ValueId(self.id.0, id),
                spec: spec.clone(),
            })
            .collect::<Vec<_>>();
        reverse(&steps, &values, &[self.id()], &[self.scalar(1.)?], targets)
    }
}
