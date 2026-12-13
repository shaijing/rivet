//! Live expressions are definition numbers in a single, task-local IR builder.
//! Runtime-only payloads have no portable dialect representation.
use super::{
    Builder, Function, Op, Primitive, TensorSpec, compilation, encode, frozen, logical_type,
};
use crate::{
    Error, Result,
    ir::{Instruction, Program},
};
use std::collections::HashMap;

pub(super) fn requires_binding(op: &Primitive) -> bool {
    let captured = |p: &Program| {
        p.inputs().iter().any(|s| !s.device.is_cpu())
            || p.instructions()
                .iter()
                .any(|s| !s.spec.device.is_cpu() || requires_binding(&s.op))
    };
    match op {
        Primitive::Constant(_) | Primitive::Index(_) | Primitive::IndexedAdd(_) => true,
        Primitive::Remat(p) => captured(p),
        Primitive::Branch(b) => b.branches().iter().any(captured),
        Primitive::Custom(rule) => captured(rule.region().1),
        _ => false,
    }
}

#[derive(Default)]
pub(super) struct Bindings(HashMap<usize, Primitive>);

impl Bindings {
    fn project(
        &self,
        steps: Vec<rivet_ir::Step>,
        inputs: &[TensorSpec],
    ) -> Result<Vec<Instruction>> {
        let mut result: Vec<Instruction> = Vec::with_capacity(steps.len());
        for step in steps {
            let op = match step.op {
                Op::Bound => self
                    .0
                    .get(&step.source)
                    .cloned()
                    .ok_or_else(|| Error::Compilation("missing trace binding".into()))?,
                op => frozen::decode(op, &frozen::spec(step.result.clone())?)?,
            };
            let operands = step
                .args
                .iter()
                .map(|&id| {
                    if id < inputs.len() {
                        &inputs[id]
                    } else {
                        &result[id - inputs.len()].spec
                    }
                })
                .collect::<Vec<_>>();
            let spec = op.infer(&operands)?;
            if logical_type(&spec)? != step.result {
                return Err(Error::Compilation(format!(
                    "trace result mismatch at instruction {}",
                    step.source
                )));
            }
            result.push(Instruction {
                op,
                args: step.args,
                spec,
            });
        }
        Ok(result)
    }
}

pub(in crate::ir) struct Trace {
    builder: Builder,
    bindings: Bindings,
    specs: Vec<TensorSpec>,
    inputs: usize,
}

impl Trace {
    pub(in crate::ir) fn new(inputs: &[TensorSpec]) -> Result<Self> {
        Ok(Self {
            builder: Builder::new(
                inputs.iter().map(logical_type).collect::<Result<_>>()?,
                vec![],
            ),
            bindings: Bindings::default(),
            specs: inputs.to_vec(),
            inputs: inputs.len(),
        })
    }

    pub(in crate::ir) fn push(
        &mut self,
        op: Primitive,
        args: &[usize],
        result: &TensorSpec,
    ) -> Result<usize> {
        let source = self.specs.len() - self.inputs;
        // A capture must keep its exact storage identity, even for a broadcast
        // view. Closed CPU regions can enter the dialect directly.
        let bound = requires_binding(&op);
        let operation = if bound { Op::Bound } else { encode(&op)? };
        let id = self
            .builder
            .push(source, operation, args, logical_type(result)?)
            .map_err(compilation)?;
        if bound {
            self.bindings.0.insert(source, op);
        }
        self.specs.push(result.clone());
        Ok(id)
    }

    pub(in crate::ir) fn copy_of(program: &Program) -> Result<Self> {
        let mut trace = Self::new(program.inputs())?;
        for step in program.instructions() {
            trace.push(step.op.clone(), &step.args, &step.spec)?;
        }
        Ok(trace)
    }

    pub(in crate::ir) fn spec(&self, id: usize) -> &TensorSpec {
        &self.specs[id]
    }

    pub(in crate::ir) fn prefix(&self, inputs: &[TensorSpec]) -> Result<Vec<Instruction>> {
        self.bindings
            .project(self.builder.prefix().map_err(compilation)?, inputs)
    }

    pub(super) fn finish_function(self, outputs: &[usize]) -> Result<(Function, Bindings)> {
        let function = self.builder.finish_inferred(outputs).map_err(compilation)?;
        Ok((function, self.bindings))
    }

    pub(in crate::ir) fn finish(
        self,
        inputs: Vec<TensorSpec>,
        outputs: &[usize],
    ) -> Result<Program> {
        let (function, bindings) = self.finish_function(outputs)?;
        let definitions = function.definitions().map_err(compilation)?;
        let steps = bindings.project(definitions.steps, &inputs)?;
        let program = Program::new(inputs, steps, definitions.returns);
        program.validate()?;
        let snapshot = super::FrozenProgram::bind_trace(&function, &program)?;
        let _ = program.body.execution.set(snapshot);
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Tensor, autograd::no_grad, ir::make_ir};
    use std::sync::Arc;

    #[test]
    fn direct_trace_shares_one_plan_and_observes_each_calls_grad_mode() -> Result<()> {
        let x = Tensor::full(3.0f64, (), &Device::Cpu)?.require_grad()?;
        let program = make_ir(
            |xs| {
                let product = xs[0].mul(&xs[1])?;
                Ok(vec![product.clone(), product])
            },
            &[TensorSpec::of(&x), TensorSpec::of(&x)],
        )?;
        let alias = program.clone();
        assert!(program.body.execution.get().is_some());
        assert!(Arc::ptr_eq(&program.body, &alias.body));
        let inputs = [x.clone(), x.clone()];
        let inference = no_grad(|| alias.run(&inputs))?;
        assert!(!inference[0].requires_grad());
        assert_eq!(inference[0].id(), inference[1].id());
        drop(program);
        let tracked = alias.run(&inputs)?;
        assert_eq!(tracked[0].id(), tracked[1].id());
        tracked[0].add(&tracked[1])?.backward()?;
        assert_eq!(x.grad()?.expect("leaf gradient").to_scalar::<f64>()?, 12.);
        assert!(!no_grad(|| alias.run(&inputs))?[0].requires_grad());
        Ok(())
    }

    #[test]
    fn prefix_is_read_only_and_capture_stays_a_view() -> Result<()> {
        let constant = Tensor::full(2f64, (), &Device::Cpu)?.broadcast_as([1_000_000, 1024])?;
        let spec = TensorSpec::of(&constant);
        let p = make_ir(
            |xs| {
                let captured = xs[0].constant(&constant)?;
                let owner = captured.trace.upgrade().expect("active trace");
                {
                    let state = owner.lock().unwrap();
                    let trace = state.as_ref().unwrap();
                    let prefix = trace.prefix(&captured.inputs)?;
                    assert_eq!(prefix.len(), 1);
                    assert!(
                        matches!(&prefix[0].op, Primitive::Constant(t) if t.id() == constant.id())
                    );
                }
                Ok(vec![xs[0].add(&captured)?])
            },
            &[spec],
        )?;
        assert_eq!(p.residuals().next().expect("capture").1.id(), constant.id());
        assert_eq!(p.outputs(), &[2]);
        Ok(())
    }
}
