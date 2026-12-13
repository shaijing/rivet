//! Pure program rewrites. No operand reordering or algebraic identities
//! that would change IEEE signed zeros, infinities or NaN propagation.
use super::{Instruction, Primitive, Program, invalid};
use crate::{DType, Result, Tensor};
use std::collections::HashMap;

#[derive(Eq, PartialEq, Hash)]
enum Attribute<'a> {
    None,
    Bits(u64),
    Remat(usize),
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
            Powf(x) => Attribute::Bits(x.to_bits()),
            Sum(a, k) | Mean(a, k) => Attribute::Axes(a, *k),
            Permute(a) => Attribute::Axes(a, false),
            Broadcast(s) | Reshape(s) => Attribute::Axes(s.dims(), false),
            Less | LoopIndex | LoopGuard | Add | Sub | Mul | Div | Pow | Atan2 | Hypot | Matmul
            | Neg | Sin | Cos | Exp | Log | Tanh | Sqrt | Sigmoid | StopGradient => Attribute::None,
        }
    }
}

impl Program {
    /// Remove unreachable instructions while preserving all input positions.
    pub fn pruned(&self) -> Self {
        self.pruned_outputs(&self.body.outputs)
    }

    pub(super) fn pruned_outputs(&self, outputs: &[usize]) -> Self {
        let n = self.body.inputs.len();
        let mut keep = vec![false; self.body.uses.len()];
        for &id in outputs {
            keep[id] = true;
        }
        for (i, step) in self.body.steps.iter().enumerate().rev() {
            // A bound violation is observable even if the carry is unused.
            if step.op.observable() {
                keep[n + i] = true;
            }
            if keep[n + i] {
                for &id in &step.args {
                    keep[id] = true;
                }
            }
        }
        let mut slots = (0..n).collect::<Vec<_>>();
        let mut steps = Vec::new();
        for (i, step) in self.body.steps.iter().enumerate() {
            slots.push(n + steps.len());
            if keep[n + i] {
                steps.push(Instruction {
                    args: step.args.iter().map(|&j| slots[j]).collect(),
                    op: step.op.clone(),
                    spec: step.spec.clone(),
                });
            }
        }
        Self::new(
            self.body.inputs.clone(),
            steps,
            outputs.iter().map(|&i| slots[i]).collect(),
        )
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
        let inputs = self
            .body
            .inputs
            .iter()
            .zip(known)
            .filter(|(_, x)| x.is_none())
            .map(|(s, _)| s.clone())
            .collect::<Vec<_>>();
        let n = inputs.len();
        let mut next = 0;
        let mut steps = Vec::new();
        let mut constants = known.to_vec();
        let mut slots = Vec::with_capacity(self.body.uses.len());
        for (x, spec) in known.iter().zip(&self.body.inputs) {
            if let Some(t) = x {
                slots.push(n + steps.len());
                steps.push(Instruction {
                    op: Primitive::Constant(t.clone()),
                    args: vec![],
                    spec: spec.clone(),
                });
            } else {
                slots.push(next);
                next += 1;
            }
        }
        let mut seen: HashMap<_, (usize, usize)> = HashMap::new();
        let _precision = crate::autograd::AutocastGuard::new(None);
        for step in &source.body.steps {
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
            let observable = step.op.observable();
            if !observable && let Some(&(slot, original)) = seen.get(&key) {
                slots.push(slot);
                let reused: Option<Tensor> = constants[original].clone();
                constants.push(reused);
                continue;
            }
            let values = step
                .args
                .iter()
                .map(|&id| constants[id].as_ref())
                .collect::<Option<Vec<_>>>();
            // A later vmap can still split this draw by logical lane.
            // Treat the result and its descendants as unknown until run.
            let output = values
                .filter(|_| {
                    !observable
                        && !matches!(
                            step.op,
                            Primitive::Random(_)
                                | Primitive::Remat(_)
                                | Primitive::Branch(_)
                                | Primitive::Custom(_)
                        )
                })
                .map(|xs| step.op.execute(&xs))
                .transpose()?;
            let slot = n + steps.len();
            if !observable {
                seen.insert(key, (slot, slots.len()));
            }
            slots.push(slot);
            steps.push(match &output {
                Some(value) => Instruction {
                    op: Primitive::Constant(value.clone()),
                    args: vec![],
                    spec: step.spec.clone(),
                },
                None => Instruction {
                    op: step.op.clone(),
                    args,
                    spec: step.spec.clone(),
                },
            });
            constants.push(output);
        }
        let result = Self::new(
            inputs,
            steps,
            source.body.outputs.iter().map(|&i| slots[i]).collect(),
        )
        .pruned();
        result.validate()?;
        Ok(result)
    }

    /// Fold closed subexpressions, share identical instructions, and prune.
    pub fn optimized(&self) -> Result<Self> {
        self.specialize(&vec![None; self.body.inputs.len()])
    }
}
