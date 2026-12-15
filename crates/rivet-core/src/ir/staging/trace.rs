//! Live expressions are definition numbers in a single, task-local IR builder.
//! Runtime-only payloads have no portable dialect representation.
use super::{
    Builder, Function, Op, Primitive, TensorSpec, compilation, encode, frozen, logical_type,
};
use crate::{
    Error, Result,
    ir::{Definition, Program},
};
use std::collections::HashMap;

pub(super) fn requires_binding(op: &Primitive) -> bool {
    let captured = |p: &Program| {
        p.inputs().iter().any(|s| !s.device.is_cpu())
            || p.body
                .steps
                .iter()
                .any(|s| !s.spec.device.is_cpu() || requires_binding(&s.op))
    };
    match op {
        Primitive::DeviceCopy(d) => !d.is_cpu(),
        Primitive::Constant(_) | Primitive::Index(_) | Primitive::IndexedAdd(_) => true,
        Primitive::Remat(p) => captured(p),
        Primitive::Loop(l) => l.regions.iter().any(captured),
        Primitive::Branch(b) => b.branches().iter().any(captured),
        Primitive::Custom(rule) => captured(rule.region().1),
        _ => false,
    }
}

#[derive(Default)]
pub(in crate::ir) struct Bindings(HashMap<(usize, usize), Primitive>);

impl Bindings {
    pub(super) fn resolve(
        &self,
        step: &crate::ir::portable::Step,
        operands: &[&TensorSpec],
    ) -> Result<(Primitive, TensorSpec)> {
        let op = match step.op.clone() {
            Op::Bound => self
                .0
                .get(&(step.source, step.result_index))
                .cloned()
                .ok_or_else(|| Error::Compilation("missing trace binding".into()))?,
            op => frozen::decode(op, &frozen::spec(step.result.clone())?)?,
        };
        let spec = op.infer(operands)?;
        if logical_type(&spec)? != step.result {
            return Err(Error::Compilation(format!(
                "trace result mismatch at instruction {}",
                step.source
            )));
        }
        Ok((op, spec))
    }
}

pub(in crate::ir) struct Trace {
    builder: Builder,
    bindings: Bindings,
    specs: Vec<TensorSpec>,
    next_source: usize,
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
            next_source: 0,
        })
    }

    pub(in crate::ir) fn push(
        &mut self,
        op: Primitive,
        args: &[usize],
        result: &TensorSpec,
    ) -> Result<usize> {
        let source = self.next_source;
        // A capture must keep its exact storage identity, even for a broadcast
        // view. Closed CPU regions can enter the dialect directly.
        let bound = requires_binding(&op);
        let operation = if bound { Op::Bound } else { encode(&op)? };
        let id = self.insert(operation, args, logical_type(result)?, result.clone())?;
        if bound {
            self.bindings.0.insert((source, 0), op);
        }

        Ok(id)
    }

    pub(in crate::ir) fn push_group(
        &mut self,
        group: &[Definition],
        args: &[usize],
    ) -> Result<Vec<usize>> {
        if let [s] = group {
            return Ok(vec![self.push(s.op.clone(), args, &s.spec)?]);
        }
        let ops = group.iter().map(|s| s.op.clone()).collect::<Vec<_>>();
        let specs = group.iter().map(|s| s.spec.clone()).collect::<Vec<_>>();
        self.push_many(&ops, args, &specs)
    }
    pub(in crate::ir) fn push_many(
        &mut self,
        projections: &[Primitive],
        args: &[usize],
        specs: &[TensorSpec],
    ) -> Result<Vec<usize>> {
        let source = self.next_source;
        if projections.is_empty() || projections.len() != specs.len() {
            return Err(Error::Compilation(
                "invalid projected result signature".into(),
            ));
        }
        let bound = projections.iter().any(requires_binding);
        let operation = if bound {
            Op::Bound
        } else {
            encode(&projections[0])?
        };
        let types = specs.iter().map(logical_type).collect::<Result<_>>()?;
        let ids = self
            .builder
            .push_many(source, operation, args, types)
            .map_err(compilation)?;
        if bound {
            for (i, p) in projections.iter().enumerate() {
                self.bindings.0.insert((source, i), p.clone());
            }
        }
        self.next_source += 1;
        self.specs.extend_from_slice(specs);
        Ok(ids)
    }
    pub(in crate::ir) fn push_tensor(
        &mut self,
        op: Op,
        args: &[usize],
        ty: crate::ir::portable::TensorType,
        device: &crate::Device,
    ) -> Result<usize> {
        let mut spec = frozen::spec(ty.clone())?;
        spec.device = device.clone();
        self.insert(op, args, ty, spec)
    }
    fn insert(
        &mut self,
        op: Op,
        args: &[usize],
        ty: crate::ir::portable::TensorType,
        spec: TensorSpec,
    ) -> Result<usize> {
        let id = self
            .builder
            .push(self.next_source, op, args, ty)
            .map_err(compilation)?;
        self.next_source += 1;
        self.specs.push(spec);
        Ok(id)
    }
    pub(in crate::ir) fn copy_of(program: &Program) -> Result<Self> {
        let mut trace = Self::new(program.inputs())?;
        for group in program.groups() {
            trace.push_group(group, &group[0].args)?;
        }
        Ok(trace)
    }

    pub(in crate::ir) fn specs(&self) -> &[TensorSpec] {
        &self.specs
    }
    pub(in crate::ir) fn spec(&self, id: usize) -> &TensorSpec {
        &self.specs[id]
    }

    pub(in crate::ir) fn prefix(&self, inputs: &[TensorSpec]) -> Result<Vec<Definition>> {
        self.builder.bind_prefix(inputs, compilation, |s, args| {
            self.bindings.resolve(s, args)
        })
    }

    pub(in crate::ir) fn finish_function(self, outputs: &[usize]) -> Result<(Function, Bindings)> {
        let function = self.builder.finish_inferred(outputs).map_err(compilation)?;
        Ok((function, self.bindings))
    }

    pub(in crate::ir) fn finish(
        self,
        inputs: Vec<TensorSpec>,
        outputs: &[usize],
    ) -> Result<Program> {
        let (function, bindings) = self.finish_function(outputs)?;
        Program::bind_function(&function, bindings, inputs)
    }
}
impl Program {
    pub(super) fn bind_function(
        function: &Function,
        bindings: Bindings,
        inputs: Vec<TensorSpec>,
    ) -> Result<Self> {
        let body = function.bind(inputs, super::compilation, |s, args| {
            bindings.resolve(s, args)
        })?;
        let execution = super::FrozenProgram::bind_trace(function, &body)?;
        Ok(Self {
            body: body.into(),
            execution,
            inspection: Default::default(),
        })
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
        assert!(program.inspection.get().is_none());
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
