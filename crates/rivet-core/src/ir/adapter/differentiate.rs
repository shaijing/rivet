//! Direct linearization of the tensor dialect. The primal builder alone
//! can emit coefficients. No tangent or cotangent exists during that phase.
use super::{
    FrozenProgram, Primitive, Program, TensorSpec, compilation, encode, frozen, import, tensor_type,
};
use crate::{
    Error, Result, Tensor,
    ir::linear::nonlinear::{self, Source},
};
use rivet_ir::{
    Builder, Function, Op, TensorType,
    linear::{Direction, LinearBuilder, VerifiedLinearFunction},
};
use std::collections::HashMap;

/// One reusable, point-independent Pliron transformation. Each evaluation
/// binds its own residual values, shared only within that call.
#[derive(Clone, Debug)]
pub struct IrLinearization {
    primal: FrozenProgram,
    forward: FrozenProgram,
    reverse: FrozenProgram,
    outputs: usize,
    linear_text: String,
    transpose_text: String,
}

impl IrLinearization {
    pub fn primal(&self) -> &FrozenProgram {
        &self.primal
    }
    pub fn linear(&self) -> &FrozenProgram {
        &self.forward
    }
    pub fn transposed(&self) -> &FrozenProgram {
        &self.reverse
    }
    pub fn linear_ir(&self) -> &str {
        &self.linear_text
    }
    pub fn transpose_ir(&self) -> &str {
        &self.transpose_text
    }
    pub fn residual_count(&self) -> usize {
        self.forward.inputs().len() - self.primal.inputs().len()
    }

    /// Return primal results and a separate residual prefix for the lowered maps.
    pub fn run(&self, inputs: &[Tensor]) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
        let mut ys = self.primal.run(inputs)?;
        let residuals = ys.split_off(self.outputs);
        Ok((ys, residuals))
    }

    pub fn jvp(
        &self,
        inputs: &[Tensor],
        directions: &[Tensor],
    ) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
        self.check_seeds(&self.forward, directions)?;
        let (ys, mut args) = self.run(inputs)?;
        args.extend_from_slice(directions);
        Ok((ys, self.forward.run(&args)?))
    }

    pub fn vjp(&self, inputs: &[Tensor], seeds: &[Tensor]) -> Result<Vec<Tensor>> {
        self.check_seeds(&self.reverse, seeds)?;
        let (_, mut args) = self.run(inputs)?;
        args.extend_from_slice(seeds);
        self.reverse.run(&args)
    }

    fn check_seeds(&self, map: &FrozenProgram, seeds: &[Tensor]) -> Result<()> {
        let expected = &map.inputs()[self.residual_count()..];
        if expected.len() != seeds.len() {
            return Err(Error::InvalidArgument {
                op: "linearize_ir",
                reason: "wrong number of seeds",
            });
        }
        for (ty, seed) in expected.iter().zip(seeds) {
            ty.check(seed)?;
        }
        Ok(())
    }

    pub fn grad(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let [output] = &self.reverse.inputs()[self.residual_count()..] else {
            return Err(scalar_error());
        };
        if output.shape.rank() != 0 {
            return Err(scalar_error());
        }
        self.vjp(inputs, &[Tensor::ones((), output.dtype, &output.device)?])
    }
}

fn scalar_error() -> Error {
    Error::InvalidArgument {
        op: "grad",
        reason: "expected exactly one scalar program output",
    }
}

impl Program {
    /// Freeze a checked primal and its forward and transposed linear maps.
    pub fn linearize_ir(&self) -> Result<IrLinearization> {
        let mut function = import(self)?;
        function.eliminate_duplicates().map_err(compilation)?;
        if self.instructions().iter().any(|s| {
            matches!(
                s.op,
                Primitive::Remat(_) | Primitive::Branch(_) | Primitive::Custom(_)
            )
        }) {
            // Region rules construct checked selection, recomputation and custom
            // blocks. Transpose before lowering either map to tensor operations.
            let verified = super::regions::restore(function.definitions().map_err(compilation)?)?;
            let pair = verified.linearize()?;
            let reverse = crate::ir::transpose(pair.linear())?;
            let (forward, linear) = pair.linear().lowered().prepare_ir(true)?;
            let (backward, transposed) = reverse.lowered().prepare_ir(true)?;
            return Ok(IrLinearization {
                primal: pair.primal().freeze(true)?,
                forward: linear,
                reverse: transposed,
                outputs: self.outputs().len(),
                linear_text: forward.text(),
                transpose_text: backward.text(),
            });
        }

        let (primal, linear, outputs) = differentiate(&function)?;
        let reverse = linear.transpose().map_err(compilation)?;
        Ok(IrLinearization {
            primal: FrozenProgram::lower(&primal)?,
            forward: FrozenProgram::lower(&linear.lower().map_err(compilation)?)?,
            reverse: FrozenProgram::lower(&reverse.lower().map_err(compilation)?)?,
            outputs,
            linear_text: linear.text(),
            transpose_text: reverse.text(),
        })
    }
}

struct Primal {
    builder: Builder,
    specs: Vec<TensorSpec>,
    saved: Vec<usize>,
    slots: HashMap<usize, usize>,
}

impl Primal {
    fn emit(&mut self, op: Primitive, args: &[usize], source: usize) -> Result<usize> {
        let inputs = args.iter().map(|&i| &self.specs[i]).collect::<Vec<_>>();
        let spec = op.infer(&inputs)?;
        let id = self
            .builder
            .push(source, encode(&op)?, args, tensor_type(&spec)?)
            .map_err(compilation)?;
        self.specs.push(spec);
        Ok(id)
    }

    fn save(&mut self, id: usize) -> usize {
        *self.slots.entry(id).or_insert_with(|| {
            self.saved.push(id);
            self.saved.len() - 1
        })
    }

    fn coefficient(
        &mut self,
        op: &Primitive,
        pos: usize,
        args: &[usize],
        output: usize,
        source: usize,
    ) -> Result<usize> {
        let input = self.specs[args[pos]].clone();
        let id = match op {
            Primitive::Mul => args[1 - pos],
            Primitive::Matmul => {
                let id = args[1 - pos];
                let shape = &self.specs[id].shape;
                if let [n] = *shape.dims() {
                    let promoted = if pos == 0 { [n, 1] } else { [1, n] };
                    self.emit(Primitive::Reshape(promoted.into()), &[id], source)?
                } else {
                    id
                }
            }
            _ => nonlinear::coefficient(
                op,
                pos,
                &input,
                |src| {
                    Ok(match src {
                        Source::Input(i) => args[i],
                        Source::Output => output,
                    })
                },
                |op, operands| {
                    let ids = operands.iter().map(|&&id| id).collect::<Vec<_>>();
                    self.emit(op, &ids, source)
                },
            )?,
        };
        Ok(self.save(id))
    }
}

fn stopped(op: &Op) -> bool {
    matches!(op, Op::StopGradient | Op::Less | Op::LoopIndex)
        || matches!(op, Op::Powf(bits) if f64::from_bits(*bits)==0.)
}

fn activity(plan: &rivet_ir::ExecutionPlan) -> Vec<bool> {
    let n = plan.inputs.len();
    let mut live = vec![false; plan.slot_count];
    for &id in &plan.returns {
        live[id] = true;
    }
    for (i, step) in plan.steps.iter().enumerate().rev() {
        if !live[n + i] || stopped(&step.op) {
            continue;
        }
        for (pos, &id) in step.args.iter().enumerate() {
            if !matches!(step.op, Op::LoopGuard) || pos == 1 {
                live[id] = true;
            }
        }
    }
    let mut active = live[..n].to_vec();
    for (i, step) in plan.steps.iter().enumerate() {
        let depends = if matches!(step.op, Op::LoopGuard) {
            active[step.args[1]]
        } else {
            step.args.iter().any(|&id| active[id])
        };
        active.push(live[n + i] && depends && !stopped(&step.op));
    }
    active
}

fn differentiate(function: &Function) -> Result<(Function, VerifiedLinearFunction, usize)> {
    let plan = function.definitions().map_err(compilation)?;
    let n = plan.inputs.len();
    let active = activity(&plan);
    let mut primal = Primal {
        builder: Builder::new(plan.inputs.clone(), vec![]),
        specs: plan
            .inputs
            .iter()
            .cloned()
            .map(frozen::spec)
            .collect::<Result<_>>()?,
        saved: vec![],
        slots: HashMap::new(),
    };
    // Emit the original primal once. Keep guards and random draws in order.
    let mut ops = Vec::with_capacity(plan.steps.len());
    for step in &plan.steps {
        let result = frozen::spec(step.result.clone())?;
        let op = frozen::decode(step.op.clone(), &result)?;
        primal.emit(op.clone(), &step.args, step.source)?;
        ops.push(op);
    }
    let mut coefficients = HashMap::new();
    for (i, (step, op)) in plan.steps.iter().zip(&ops).enumerate() {
        if !active[n + i] || matches!(op, Primitive::Powf(1.)) {
            continue;
        }
        if nonlinear::supports(op) || matches!(op, Primitive::Mul | Primitive::Matmul) {
            for (pos, &id) in step.args.iter().enumerate() {
                if active[id] {
                    let slot = primal.coefficient(op, pos, &step.args, n + i, step.source)?;
                    coefficients.insert((i, pos), slot);
                }
            }
        }
    }
    let residuals = primal
        .saved
        .iter()
        .map(|&id| tensor_type(&primal.specs[id]))
        .collect::<Result<Vec<_>>>()?;
    let mut b = LinearBuilder::new(residuals, plan.inputs.clone(), plan.outputs.clone());
    let mut values = Vec::with_capacity(plan.slot_count);
    for (i, &used) in active[..n].iter().enumerate() {
        values.push(if used {
            Some(b.direction(i).map_err(compilation)?)
        } else {
            None
        });
    }
    for (i, step) in plan.steps.iter().enumerate() {
        let mut total = None;
        if active[n + i] {
            for (pos, &id) in step.args.iter().enumerate() {
                let Some(d) = values[id] else { continue };
                if matches!(step.op, Op::LoopGuard) && pos == 0 {
                    continue;
                }
                let factor = coefficients.get(&(i, pos)).copied();
                let term = term(&mut b, step, d, pos, factor).map_err(compilation)?;
                total = Some(match total {
                    None => term,
                    Some(prev) => b.add(prev, term).map_err(compilation)?,
                });
            }
        }
        values.push(total);
    }
    let mut roots = Vec::new();
    for (&id, ty) in plan.returns.iter().zip(&plan.outputs) {
        roots.push(match values[id] {
            Some(d) => d,
            None => b.zero(ty.clone()).map_err(compilation)?,
        });
    }
    let linear = b.finish(&roots).map_err(compilation)?;
    let mut outputs = plan.returns;
    let count = outputs.len();
    outputs.extend(primal.saved);
    let primal = primal
        .builder
        .finish_inferred(&outputs)
        .map_err(compilation)?;
    Ok((primal, linear, count))
}

type BuildResult<T> = std::result::Result<T, rivet_ir::IrError>;

fn expand(b: &mut LinearBuilder, x: Direction, to: &TensorType) -> BuildResult<Direction> {
    if b.direction_type(x)? == *to {
        Ok(x)
    } else {
        b.apply(Op::Broadcast, x, to.clone())
    }
}

fn term(
    b: &mut LinearBuilder,
    step: &rivet_ir::Step,
    d: Direction,
    pos: usize,
    factor: Option<usize>,
) -> BuildResult<Direction> {
    let to = &step.result;
    if let Some(slot) = factor {
        let r = b.residual(slot)?;
        if matches!(step.op, Op::Matmul) {
            let left = pos == 1;
            let mut x = d;
            let mut ty = b.direction_type(x)?;
            if let [n] = ty.dims[..] {
                ty.dims = if left { vec![n, 1] } else { vec![1, n] };
                x = b.apply(Op::Reshape, x, ty.clone())?;
            }
            let mut batch = to.dims.clone();
            // Vector promotion removes one or two result axes. Recover the
            // exact matrix batch prefix from both operand ranks.
            let coefficient = b.residual_type(r)?;
            let rank = ty.dims.len().max(coefficient.dims.len());
            batch.truncate(rank - 2);
            batch.extend_from_slice(&ty.dims[ty.dims.len() - 2..]);
            ty.dims = batch;
            x = expand(b, x, &ty)?;
            let y = b.matmul(r, x, left, false)?;
            return if b.direction_type(y)? == *to {
                Ok(y)
            } else {
                b.apply(Op::Reshape, y, to.clone())
            };
        }
        let d = if let Op::Mean(axes, keep) = &step.op {
            b.apply(Op::Sum(axes.clone(), *keep), d, to.clone())?
        } else {
            expand(b, d, to)?
        };
        return b.scale(r, d);
    }
    match &step.op {
        Op::Add | Op::Sub => {
            let term = expand(b, d, to)?;
            if matches!(step.op, Op::Sub) && pos == 1 {
                b.apply(Op::Neg, term, to.clone())
            } else {
                Ok(term)
            }
        }
        Op::LoopGuard | Op::Powf(_) => Ok(d),
        Op::IndexedAdd(_) if pos == 0 => Ok(d),
        Op::IndexedAdd(data) => b.apply(Op::Index(data.clone()), d, to.clone()),
        _ => b.apply(step.op.clone(), d, to.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Device, RandomKey, ir::make_ir};

    fn close(a: &Tensor, b: &Tensor) -> Result<()> {
        assert_eq!(TensorSpec::of(a), TensorSpec::of(b));
        for (x, y) in a.to_vec::<f64>()?.into_iter().zip(b.to_vec::<f64>()?) {
            assert!((x - y).abs() < 1e-9 * (1. + y.abs()), "{x} != {y}");
        }
        Ok(())
    }

    fn check(p: &Program, xs: &[Tensor]) -> Result<()> {
        let key = RandomKey::new(4);
        let directions = xs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                key.fold_in(i as u64)
                    .normal(x.shape(), x.dtype(), x.device())
            })
            .collect::<Result<Vec<_>>>()?;
        let pair = p.linearize_ir()?;
        let (ys, dy) = pair.jvp(xs, &directions)?;
        let seeds = ys
            .iter()
            .enumerate()
            .map(|(i, x)| {
                key.fold_in(i as u64 + 30)
                    .normal(x.shape(), x.dtype(), x.device())
            })
            .collect::<Result<Vec<_>>>()?;
        let dx = pair.vjp(xs, &seeds)?;
        let old = p.jvp()?.run(&[xs, &directions].concat())?;
        assert_eq!(old.len(), ys.len() + dy.len());
        for (a, b) in ys.iter().chain(&dy).zip(&old) {
            close(a, b)?;
        }
        let expected = p.vjp()?.run(&[xs, &seeds].concat())?;
        assert_eq!(dx.len(), expected.len());
        for (a, b) in dx.iter().zip(&expected) {
            close(a, b)?;
        }
        let dot = |a: &[Tensor], b: &[Tensor]| -> Result<f64> {
            a.iter().zip(b).try_fold(0., |total, (x, y)| {
                Ok(total + x.mul(y)?.sum_all()?.to_scalar::<f64>()?)
            })
        };
        assert!((dot(&dy, &seeds)? - dot(&directions, &dx)?).abs() < 1e-8);
        let (_, linear, _) = differentiate(&import(p)?)?;
        let double = linear
            .transpose()
            .map_err(compilation)?
            .transpose()
            .map_err(compilation)?;
        let lowered = FrozenProgram::lower(&double.lower().map_err(compilation)?)?;
        let (_, mut args) = pair.run(xs)?;
        args.extend(directions);
        let result = lowered.run(&args)?;
        assert_eq!(result.len(), dy.len());
        for (a, b) in result.iter().zip(&dy) {
            close(a, b)?;
        }
        Ok(())
    }

    #[test]
    fn direct_linearization_shared_values_and_inactive_paths() -> Result<()> {
        let x = Tensor::from_slice(&[0.2f64, 0.5, 0.8], [3], &Device::Cpu)?;
        let p = make_ir(
            |xs| {
                let a = xs[0].square()?;
                let inactive = xs[0].log()?.stop_gradient()?;
                Ok(vec![a.add(&a.sin()?)?.add(&inactive)?.sum_all()?])
            },
            &[TensorSpec::of(&x)],
        )?;
        let pair = p.linearize_ir()?;
        assert_eq!(pair.residual_count(), 2);
        let xs = [x];
        close(&pair.grad(&xs)?[0], &p.grad()?.run(&xs)?[0])?;
        assert!(pair.vjp(&xs, &xs).is_err());
        assert!(pair.jvp(&xs, &[]).is_err());
        check(&p, &xs)
    }

    #[test]
    fn direct_matrix_and_broadcast_transposes() -> Result<()> {
        for (a, b) in [
            (vec![2, 3], vec![3, 4]),
            (vec![3], vec![2, 3, 4]),
            (vec![2, 1, 4, 3], vec![5, 3, 2]),
            (vec![2, 4, 3], vec![3]),
            (vec![3], vec![3]),
            (vec![0, 2, 3], vec![3, 4]),
        ] {
            let x = RandomKey::new(1).uniform(a, DType::F64, &Device::Cpu)?;
            let w = RandomKey::new(2).uniform(b, DType::F64, &Device::Cpu)?;
            let p = make_ir(
                |xs| {
                    let y = xs[0].matmul(&xs[1])?;
                    Ok(vec![y.clone(), y])
                },
                &[TensorSpec::of(&x), TensorSpec::of(&w)],
            )?;
            let pair = p.linearize_ir()?;
            assert!(pair.grad(&[x.clone(), w.clone()]).is_err());
            check(&p, &[x, w])?;
        }
        Ok(())
    }

    #[test]
    fn direct_index_reduction_and_zero_transposes() -> Result<()> {
        let ids = Tensor::from_slice(&[1i64, 1, 0], 3, &Device::Cpu)?;
        let x = RandomKey::new(3).uniform([2, 1], DType::F64, &Device::Cpu)?;
        let y = RandomKey::new(4).uniform([1, 4], DType::F64, &Device::Cpu)?;
        let p = make_ir(
            |xs| {
                let z = xs[0].div(&xs[1])?.tanh()?.index_select(&ids, 0)?;
                Ok(vec![
                    z.permute(&[1, 0])?.mean(&[1], false)?,
                    xs[0].stop_gradient()?,
                    z.sum(&[0], true)?,
                ])
            },
            &[TensorSpec::of(&x), TensorSpec::of(&y)],
        )?;
        check(&p, &[x, y])
    }
}
