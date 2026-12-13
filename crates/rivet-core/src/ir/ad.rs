//! Differentiate the SSA program itself. The generated expressions contain
//! only ordinary primitives, so every resulting program can be transformed
//! again. A missing tangent or adjoint denotes the typed additive identity.
use super::linear::{
    fragment::Fragment,
    nonlinear::{self, Source},
};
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
    let output = &y.spec().shape;
    if matches!(step.op, LoopGuard) {
        return if position == 0 {
            Ok(None)
        } else {
            d.bind(LoopGuard, &[input(0), d]).map(Some)
        };
    }
    if let Remat(p) = &step.op {
        let differentiated = if transpose { p.vjp()? } else { p.jvp()? };
        return Ok(differentiated.replay(&[x.clone(), d.clone()])?.pop());
    }
    if let Custom(c) = &step.op {
        return c.local(values, step, position, d, transpose);
    }
    if let Branch(b) = &step.op {
        if position == 0 {
            return Ok(None);
        }
        let args = step
            .args
            .iter()
            .map(|&i| &values[i])
            .chain([d])
            .collect::<Vec<_>>();
        return y
            .bind(Branch(b.partial(position - 1, transpose)?), &args)
            .map(Some);
    }
    if let Some(fragment) = Fragment::stage(
        &step.op,
        &step.args,
        x.spec(),
        [position == 0, position == 1],
    )? {
        return fragment
            .expression(values, target, output, position, d, transpose)
            .map(Some);
    }
    match &step.op {
        Constant(_) | Scalar(..) | Less | LoopIndex | StopGradient | Powf(0.) => return Ok(None),
        Powf(1.) => return Ok(Some(d.clone())),
        Matmul => {
            return super::linear::matrix::expression(
                input(position).spec(),
                input(1 - position),
                position == 1,
                output,
                d,
                transpose,
            )
            .map(Some);
        }
        _ => {}
    }
    let coefficient = nonlinear::coefficient(
        &step.op,
        position,
        x.spec(),
        |source| {
            Ok(match source {
                Source::Input(i) => input(i).clone(),
                Source::Output => y.clone(),
            })
        },
        |op, args| y.bind(op, args),
    )?;
    // Mean scales a sum, and elementwise operations scale a broadcast.
    // Their transposes apply the diagonal map before undoing the shape change.
    let shape = match &step.op {
        Mean(axes, keep) => Fragment::sum(target, axes, *keep),
        _ if target != output => Fragment::Broadcast(target.clone()),
        _ => return d.mul(&coefficient).map(Some),
    };
    if transpose {
        shape.expression(
            values,
            target,
            output,
            position,
            &d.mul(&coefficient)?,
            true,
        )
    } else {
        shape
            .expression(values, target, output, position, d, false)?
            .mul(&coefficient)
    }
    .map(Some)
}

impl Program {
    pub(super) fn replay_values(&self, inputs: &[Expr]) -> Result<Vec<Expr>> {
        let mut values = Vec::with_capacity(inputs.len() + self.body.steps.len());
        values.extend_from_slice(inputs);
        for step in &self.body.steps {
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
        self.jvp_active(&vec![true; self.body.inputs.len()])
    }

    pub(super) fn jvp_active(&self, active: &[bool]) -> Result<Self> {
        let n = self.body.inputs.len();
        if n == 0 {
            // Fully specialized programs have no input to anchor a new trace.
            let mut steps = self.body.steps.clone();
            let mut outputs = self.body.outputs.clone();
            for &id in &self.body.outputs {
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
            let result = Self::new(Vec::new(), steps, outputs);
            result.validate()?;
            return Ok(result);
        }
        let mut specs = self.body.inputs.clone();
        specs.extend(
            self.body
                .inputs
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
                for (i, step) in self.body.steps.iter().enumerate() {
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
                let mut result = Vec::with_capacity(2 * self.body.outputs.len());
                result.extend(self.body.outputs.iter().map(|&id| values[id].clone()));
                for &id in &self.body.outputs {
                    result.push(finish(tangents[id].clone(), &values[id])?);
                }
                Ok(result)
            },
            &specs,
        )
        .and_then(|program| {
            let result = program.pruned();
            result.validate()?;
            Ok(result)
        })
    }

    /// Return a program taking all primals followed by one cotangent per
    /// output, and returning one gradient per input in declaration order.
    pub fn vjp(&self) -> Result<Self> {
        self.transpose_program(false)
    }

    /// Differentiate a program with one rank-zero output in every input.
    pub fn grad(&self) -> Result<Self> {
        if self.body.outputs.len() != 1 || self.spec(self.body.outputs[0]).shape.rank() != 0 {
            return Err(Error::InvalidArgument {
                op: "grad",
                reason: "expected exactly one scalar program output",
            });
        }
        self.transpose_program(true)
    }

    fn transpose_program(&self, scalar: bool) -> Result<Self> {
        let n = self.body.inputs.len();
        let mut specs = self.body.inputs.clone();
        if !scalar {
            specs.extend(self.body.outputs.iter().map(|&id| self.spec(id).clone()));
        }
        if n == 0 {
            return Ok(Self::new(specs, Vec::new(), Vec::new()));
        }
        make_ir(
            |xs| {
                let values = self.replay_values(&xs[..n])?;
                let seeds = if scalar {
                    vec![values[self.body.outputs[0]].scalar(1.)?]
                } else {
                    xs[n..].to_vec()
                };
                reverse(
                    &self.body.steps,
                    &values,
                    &self.body.outputs,
                    &seeds,
                    &values[..n],
                )
            },
            &specs,
        )
        .and_then(|program| {
            let result = program.pruned();
            result.validate()?;
            Ok(result)
        })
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
        if !matches!(
            step.op,
            Primitive::Less | Primitive::LoopIndex | Primitive::StopGradient | Primitive::Powf(0.)
        ) && step.args.iter().any(|&id| depends[id])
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
            .prefix(&self.inputs)?;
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
