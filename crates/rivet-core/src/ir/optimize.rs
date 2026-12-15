//! Pure program rewrites. No operand reordering or algebraic identities
//! that would change IEEE signed zeros, infinities or NaN propagation.
use super::{Primitive, Program, Trace, invalid};
use crate::{DType, Result, Tensor};
use std::collections::HashMap;

#[derive(Eq, PartialEq, Hash)]
enum Attribute<'a> {
    None,
    Function(super::MatrixFunction),
    Device(crate::DeviceLocation),
    Bits(u64),
    Remat(usize),
    Loop(usize, crate::ir::portable::LoopInfo),
    Custom(usize),
    Cast(DType),
    Special(crate::Special),
    Branch((usize, usize)),
    Index((u64, usize, &'a [usize], bool)),
    Scalar(u64, DType),
    Random(
        crate::RandomKey,
        &'a crate::Shape,
        DType,
        crate::DeviceLocation,
        usize,
    ),
    Axes(&'a [usize], bool),
}

impl Primitive {
    fn attribute(&self) -> Attribute<'_> {
        use Primitive::*;
        match self {
            Remat(p) => Attribute::Remat(std::sync::Arc::as_ptr(p).addr()),
            Custom(c) => Attribute::Custom(c.key()),
            Loop(l) => Attribute::Loop(l.regions.as_ptr().addr(), l.info),
            Branch(b) => Attribute::Branch(b.key()),
            Constant(t) => Attribute::Bits(t.id().as_u64()),
            Scalar(x, d) => Attribute::Scalar(x.to_bits(), *d),
            Random(draw) => {
                let spec = draw.spec();
                Attribute::Random(
                    draw.key(),
                    &spec.shape,
                    spec.dtype,
                    spec.device.location(),
                    draw.batch_rank(),
                )
            }
            Index(action) | IndexedAdd(action) => Attribute::Index(action.key()),
            Special(op) => Attribute::Special(*op),
            Cast(dtype) => Attribute::Cast(*dtype),
            DeviceCopy(d) => Attribute::Device(d.location()),
            Factor(f) | FactorJvp(f) | FactorVjp(f) => Attribute::Function(*f),
            Powf(x) => Attribute::Bits(x.to_bits()),
            Sum(a, k) | Mean(a, k) | Min(a, k) | Max(a, k) => Attribute::Axes(a, *k),
            Permute(a) => Attribute::Axes(a, false),
            Broadcast(s) | Reshape(s) => Attribute::Axes(s.dims(), false),
            Less | Eq | Ne | Le | Ge | LoopIndex | LoopGuard | Add | Sub | Mul | Div | Pow
            | Atan2 | Hypot | Abs | WhereCond | Minimum | Maximum | Matmul | Neg | Floor | Copy
            | Contiguous | ForceContiguous | Sin | Cos | Log1p | Expm1 | Asin | Acos | Atan
            | Sinh | Cosh | Asinh | Acosh | Atanh | Deg2Rad | Rad2Deg | Softplus | Exp | Log
            | Tanh | Sqrt | Sigmoid | StopGradient => Attribute::None,
        }
    }
}

impl Program {
    /// Remove unreachable instructions while preserving all input positions.
    pub fn pruned(&self) -> Self {
        self.pruned_outputs(&self.body.outputs)
    }

    /// Reverse reachability from results and optionally effects. A cut
    /// operand is supplied by another stage, so its producer is not live here.
    pub(super) fn live_values(
        &self,
        outputs: &[usize],
        effects: bool,
        mut cut: impl FnMut(usize) -> bool,
    ) -> Vec<bool> {
        let n = self.inputs().len();
        let mut live = vec![false; self.body.uses.len()];
        for &id in outputs {
            live[id] = true;
        }
        for (i, step) in self.body.steps.iter().enumerate().rev() {
            live[n + i] |= effects && step.op.observable();
            if live[n + i] {
                for &id in &step.args {
                    if !cut(id) {
                        live[id] = true;
                    }
                }
            }
        }
        live
    }

    pub(super) fn pruned_outputs(&self, outputs: &[usize]) -> Self {
        let n = self.inputs().len();
        let live = self.live_values(outputs, true, |_| false);
        if live[n..].iter().all(|v| *v) && outputs == self.outputs() {
            return self.clone();
        }
        self.subprogram(0..n, &live, outputs)
            .expect("verified subgraph")
    }

    pub(super) fn subprogram(
        &self,
        inputs: impl IntoIterator<Item = usize>,
        live: &[bool],
        outputs: &[usize],
    ) -> Result<Self> {
        let mut slots = vec![usize::MAX; live.len()];
        let mut specs = Vec::new();
        for id in inputs {
            slots[id] = specs.len();
            specs.push(self.spec(id).clone());
        }
        let mut trace = Trace::new(&specs)?;
        for (op, group) in self.operations().zip(self.groups()) {
            if op.results.iter().any(|&id| live[id]) {
                let args = op.operands.iter().map(|&i| slots[i]).collect::<Vec<_>>();
                for (&id, new_id) in op.results.iter().zip(trace.push_group(group, &args)?) {
                    if live[id] {
                        slots[id] = new_id;
                    }
                }
            }
        }
        let returns = outputs.iter().map(|&i| slots[i]).collect::<Vec<_>>();
        trace.finish(specs, &returns)
    }

    /// Fix selected inputs and evaluate their entirely known descendants
    /// once. Only constants needed by the remaining graph survive.
    pub fn specialize(&self, known: &[Option<Tensor>]) -> Result<Self> {
        if known.len() != self.body.inputs.len() {
            return Err(invalid("expected one specialization slot per input"));
        }
        for (x, spec) in known.iter().zip(&self.body.inputs) {
            if let Some(x) = x {
                spec.check(x)?;
                if x.requires_grad() {
                    return Err(invalid("specialization cannot freeze a tracked input"));
                }
            }
        }
        let source = self.pruned();
        let static_values =
            source.known_values(&known.iter().map(Option::is_some).collect::<Vec<_>>());
        let inputs = self
            .body
            .inputs
            .iter()
            .zip(known)
            .filter(|(_, x)| x.is_none())
            .map(|(s, _)| s.clone())
            .collect::<Vec<_>>();
        let mut next = 0;
        let mut trace = Trace::new(&inputs)?;
        let mut constants = known.to_vec();
        let mut slots = Vec::with_capacity(self.body.uses.len());
        for (x, spec) in known.iter().zip(&self.body.inputs) {
            if let Some(t) = x {
                slots.push(trace.push(Primitive::Constant(t.clone()), &[], spec)?);
            } else {
                slots.push(next);
                next += 1;
            }
        }
        let mut seen: HashMap<_, (usize, usize)> = HashMap::new();
        let _precision = crate::autograd::AutocastGuard::new(None);
        for group in source.groups() {
            let step = &group[0];
            if group.len() > 1 {
                let args = step.args.iter().map(|&id| slots[id]).collect::<Vec<_>>();
                slots.extend(trace.push_group(group, &args)?);
                constants.resize(slots.len(), None);
                continue;
            }
            // An identity used to isolate argument occurrences during
            // tracing can disappear after adjoints have been assembled.
            if let Primitive::Reshape(shape) = &step.op
                && shape == &source.spec(step.args[0]).shape
            {
                let id = step.args[0];
                slots.push(slots[id]);
                constants.push(constants[id].clone());
                continue;
            }
            let args = step.args.iter().map(|&id| slots[id]).collect::<Vec<_>>();
            let key = (step.op.name(), step.op.attribute(), args.clone());
            let observable = step.op.observable()
                || matches!(step.op, Primitive::Copy | Primitive::ForceContiguous);
            if !observable && let Some(&(slot, original)) = seen.get(&key) {
                slots.push(slot);
                let reused: Option<Tensor> = constants[original].clone();
                constants.push(reused);
                continue;
            }
            let output = if static_values[slots.len()] {
                let xs = step
                    .args
                    .iter()
                    .map(|&id| constants[id].as_ref().expect("known operand"))
                    .collect::<Vec<_>>();
                Some(step.op.execute(&xs)?)
            } else {
                None
            };
            let slot = match &output {
                Some(value) => trace.push(Primitive::Constant(value.clone()), &[], &step.spec)?,
                None => trace.push(step.op.clone(), &args, &step.spec)?,
            };
            if !observable {
                seen.insert(key, (slot, slots.len()));
            }
            slots.push(slot);
            constants.push(output);
        }
        Ok(trace
            .finish(
                inputs,
                &source
                    .outputs()
                    .iter()
                    .map(|&i| slots[i])
                    .collect::<Vec<_>>(),
            )?
            .pruned())
    }

    /// Fold closed subexpressions, share identical instructions, and prune.
    pub fn optimized(&self) -> Result<Self> {
        self.specialize(&vec![None; self.body.inputs.len()])
    }
}
