//! Lower the device-independent slot plan into a Rivet tensor interpreter.
use super::{OperationInfo, Producer, ValueInfo};
use super::{Primitive, TensorSpec, attributes};
use crate::ir::portable::{Function, Op, RegionKind, TensorType};
use crate::{DType, Device, Error, Result, Tensor, ir::ProgramEffect};
use std::sync::Arc;

mod interpreter;
use interpreter::{ExecutionPlan, Opcode, Step};

#[derive(Debug)]
struct ProgramSignature {
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
}

#[derive(Debug, Default)]
struct ConstantPool(Vec<Tensor>);

#[derive(Debug)]
struct Snapshot {
    // Stable definition numbers survive interpreter slot reuse. Live device
    // traces only need this second view when explicitly exported.
    fingerprint: std::sync::OnceLock<u64>,
    definitions: std::sync::OnceLock<Arc<crate::ir::portable::ExecutionPlan>>,
    signature: ProgramSignature,
    constants: ConstantPool,
    plan: ExecutionPlan,
    effects: Vec<ProgramEffect>,
}

/// A verified CPU execution plan independent of the source graph and Pliron context.
/// Clones share immutable metadata and constant storage, never execution slots.
#[derive(Clone, Debug)]
pub struct FrozenProgram(Arc<Snapshot>);

impl FrozenProgram {
    /// Process-local semantic hash excluding diagnostic source indices.
    /// Cache lookup also checks semantic equality to handle collisions.
    pub fn fingerprint(&self) -> Result<u64> {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let definitions = self.definitions()?;
        Ok(*self.0.fingerprint.get_or_init(|| {
            let mut h = DefaultHasher::new();
            crate::ir::semantic::SemanticKey(definitions).hash(&mut h);
            h.finish()
        }))
    }

    /// Reconstruct the portable tensor dialect for backend inspection.
    pub fn pliron_ir(&self) -> Result<String> {
        Ok(self
            .definitions()?
            .thaw()
            .map_err(super::compilation)?
            .text())
    }
    pub(super) fn export(&self, program: &crate::ir::Program) -> Result<Self> {
        if self.0.definitions.get().is_none() {
            let defs = super::regions::body(program)?;
            let _ = self.0.definitions.set(Arc::new(defs));
        }
        Ok(self.clone())
    }
    pub(in crate::ir) fn definitions(&self) -> Result<&Arc<crate::ir::portable::ExecutionPlan>> {
        self.0
            .definitions
            .get()
            .ok_or_else(|| invalid("live trace has no portable definitions"))
    }
    pub(in crate::ir) fn restore(&self) -> Result<crate::ir::Program> {
        let plan = self.definitions()?;
        if plan
            .steps
            .iter()
            .any(|s| matches!(s.op, Op::Region(RegionKind::Call, _)))
        {
            let function = super::operations::inline_calls(plan)?;
            return crate::ir::Program::bind_function(
                &function,
                Default::default(),
                self.inputs().to_vec(),
            );
        }
        let function = plan.thaw().map_err(super::compilation)?;
        let bindings = super::trace::Bindings::default();
        let body = function.bind(self.inputs().to_vec(), super::compilation, |s, args| {
            bindings.resolve(s, args)
        })?;
        Ok(crate::ir::Program {
            body: body.into(),
            execution: self.clone(),
            inspection: Default::default(),
        })
    }

    /// Restore a transformable program, inlining closed calls.
    pub fn as_program(&self) -> Result<crate::ir::Program> {
        self.restore()
    }
    pub fn operations(&self) -> impl ExactSizeIterator<Item = &OperationInfo> {
        self.0.plan.steps.iter().map(|s| &s.info)
    }
    pub fn outputs(&self) -> &[usize] {
        &self.0.plan.output_ids
    }
    pub fn values(&self) -> Vec<ValueInfo> {
        let mut values = self
            .inputs()
            .iter()
            .enumerate()
            .map(|(i, s)| ValueInfo {
                spec: s.clone(),
                ty: s.value_type(),
                producer: Producer::Argument(i),
            })
            .collect::<Vec<_>>();
        for (operation, step) in self.0.plan.steps.iter().enumerate() {
            values.extend(
                step.results
                    .iter()
                    .enumerate()
                    .map(|(result, (s, _))| ValueInfo {
                        spec: s.clone(),
                        ty: self.0.plan.types[step.info.results[result]].clone(),
                        producer: Producer::Operation { operation, result },
                    }),
            );
        }
        values
    }
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.0.signature.inputs
    }

    pub fn output_specs(&self) -> Vec<TensorSpec> {
        self.0.signature.outputs.clone()
    }

    /// Ordered observable operations, using original instruction positions.
    pub fn effects(&self) -> &[ProgramEffect] {
        &self.0.effects
    }

    pub fn instruction_count(&self) -> usize {
        self.0.plan.steps.len()
    }

    /// Original zero-based instruction positions in execution order after CSE.
    pub fn source_indices(&self) -> Vec<usize> {
        self.operations().map(|step| step.source).collect()
    }

    /// Execute with independent, call-local storage for intermediate values.
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.0
            .plan
            .run(&self.0.signature, &self.0.constants, inputs)
    }
}

fn invalid(message: &str) -> Error {
    Error::Compilation(format!("Pliron: {message}"))
}

pub(in crate::ir) fn spec(ty: TensorType) -> Result<TensorSpec> {
    let dtype = ty.element.try_into()?;
    TensorSpec::new(ty.dims, dtype, Device::Cpu)
}

pub(super) fn decode(op: Op, result: &TensorSpec) -> Result<Primitive> {
    Ok(match op {
        Op::Region(kind, bodies) => super::regions::decode(kind, bodies, result)?,
        Op::Bound => return Err(invalid("runtime binding requires its source trace")),
        Op::Constant(bits) => {
            if bits.len() != result.shape.checked_elem_count()? {
                return Err(invalid("constant size differs from its result type"));
            }
            let value = match result.dtype {
                DType::F32 => {
                    let values = bits
                        .iter()
                        .map(|&bits| {
                            u32::try_from(bits)
                                .map(f32::from_bits)
                                .map_err(|_| invalid("invalid F32 bits"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Tensor::from_vec(values, &result.shape, &Device::Cpu)?
                }
                DType::F64 => Tensor::from_vec(
                    bits.iter().copied().map(f64::from_bits).collect(),
                    &result.shape,
                    &Device::Cpu,
                )?,
                DType::F16 | DType::BF16 => {
                    let bits = bits
                        .into_iter()
                        .map(|v| u16::try_from(v).map_err(|_| invalid("invalid 16-bit constant")))
                        .collect::<Result<Vec<_>>>()?;
                    if result.dtype == DType::F16 {
                        Tensor::from_vec(
                            bits.into_iter().map(half::f16::from_bits).collect(),
                            &result.shape,
                            &Device::Cpu,
                        )?
                    } else {
                        Tensor::from_vec(
                            bits.into_iter().map(half::bf16::from_bits).collect(),
                            &result.shape,
                            &Device::Cpu,
                        )?
                    }
                }
                dtype => {
                    let raw = bits.into_iter().map(|v| v as i64).collect::<Vec<_>>();
                    let t = Tensor::from_vec(raw.clone(), &result.shape, &Device::Cpu)?
                        .to_dtype(dtype)?;
                    if t.to_dtype(DType::I64)?.to_vec::<i64>()? != raw {
                        return Err(invalid("integer constant out of range"));
                    }
                    t
                }
            };
            Primitive::Constant(value)
        }
        Op::Scalar(bits) => Primitive::Scalar(f64::from_bits(bits), result.dtype),
        Op::DeviceCopy(name) => Primitive::DeviceCopy(name.parse()?),
        Op::Factor(name) => Primitive::Factor(super::super::MatrixFunction::parse(&name)?),
        Op::FactorJvp(name) => Primitive::FactorJvp(super::super::MatrixFunction::parse(&name)?),
        Op::FactorVjp(name) => Primitive::FactorVjp(super::super::MatrixFunction::parse(&name)?),
        Op::Powf(bits) => Primitive::Powf(f64::from_bits(bits)),
        Op::Permute(order) => Primitive::Permute(order),
        Op::Mean(axes, keep) => Primitive::Mean(axes, keep),
        Op::Min(axes, keep) => Primitive::Min(axes, keep),
        Op::Max(axes, keep) => Primitive::Max(axes, keep),
        Op::Sum(axes, keep) => Primitive::Sum(axes, keep),
        Op::Cast => Primitive::Cast(result.dtype),
        Op::Reshape => Primitive::Reshape(result.shape.clone()),
        Op::Broadcast => Primitive::Broadcast(result.shape.clone()),
        Op::Index(data) => Primitive::Index(attributes::decode_index(data)?),
        Op::IndexedAdd(data) => Primitive::IndexedAdd(attributes::decode_index(data)?),
        Op::Random {
            distribution,
            key,
            batch_rank,
        } => Primitive::Random(attributes::decode_draw(
            &distribution,
            key,
            batch_rank,
            result,
        )?),
        Op::Special { name, parameters } => {
            Primitive::Special(attributes::decode_special(&name, &parameters)?)
        }
        unit => Primitive::from_unit(unit).ok_or_else(|| invalid("missing primitive decoder"))?,
    })
}

impl FrozenProgram {
    pub(super) fn bind_trace(function: &Function, body: &crate::ir::BoundBlock) -> Result<Self> {
        let plan = function.freeze().map_err(super::compilation)?;
        let signature = ProgramSignature {
            inputs: body.inputs.clone(),
            outputs: body
                .outputs
                .iter()
                .map(|&i| {
                    if i < body.inputs.len() {
                        body.inputs[i].clone()
                    } else {
                        body.steps[i - body.inputs.len()].spec.clone()
                    }
                })
                .collect(),
        };
        Self::lower_plan(plan, signature, Some(body))
    }

    fn lower_plan(
        plan: crate::ir::portable::ExecutionPlan,
        signature: ProgramSignature,
        body: Option<&crate::ir::BoundBlock>,
    ) -> Result<Self> {
        let mut effects = vec![];
        let mut constants = ConstantPool::default();
        let mut steps = Vec::with_capacity(plan.steps.len());
        for step in &plan.steps {
            let args = step
                .operands
                .iter()
                .map(|&id| plan.slot(id).map_err(super::compilation))
                .collect::<Result<Vec<_>>>()?;
            let results = step
                .results
                .iter()
                .map(|&id| {
                    let result = if let Some(body) = body {
                        body.steps[id - body.inputs.len()].spec.clone()
                    } else {
                        spec(plan.values[id].tensor_type().map_err(super::compilation)?)?
                    };
                    Ok((result, plan.slots[id]))
                })
                .collect::<Result<Vec<_>>>()?;
            let (kind, opcode) = if let Op::Region(RegionKind::Call, regions) = &step.op {
                let callee = Self::lower(&regions[0].thaw().map_err(super::compilation)?)?;
                for effect in callee.effects() {
                    let mut effect = effect.clone();
                    effect.path.splice(0..0, [step.source, 0]);
                    effects.push(effect);
                }
                (crate::OpKind::Call, Opcode::Call(callee, args))
            } else {
                let id = *step
                    .results
                    .first()
                    .ok_or_else(|| invalid("missing operation result"))?;
                let op = if let Some(body) = body {
                    body.steps[id - body.inputs.len()].op.clone()
                } else {
                    let op = decode(step.op.clone(), &results[0].0)?;
                    let specs = step
                        .operands
                        .iter()
                        .map(|&i| spec(plan.values[i].tensor_type().map_err(super::compilation)?))
                        .collect::<Result<Vec<_>>>()?;
                    if op.infer(&specs.iter().collect::<Vec<_>>())? != results[0].0 {
                        return Err(invalid("result signature mismatch"));
                    }
                    op
                };
                op.collect_effects(&mut vec![step.source], &mut effects);
                (op.kind(), Opcode::lower(op, &args, &mut constants)?)
            };
            if !matches!(step.op, Op::Bound) && step.op.kind().map_err(super::compilation)? != kind
            {
                return Err(invalid(
                    "runtime and portable operation identities disagree",
                ));
            }
            steps.push(Step {
                opcode,
                info: OperationInfo {
                    name: kind.name(),
                    kind,
                    source: step.source,
                    operands: step.operands.to_vec(),
                    results: step.results.to_vec(),
                },
                results,
                release: step.release.clone(),
            });
        }
        let returns = plan
            .returns
            .iter()
            .map(|&id| plan.slot(id).map_err(super::compilation))
            .collect::<Result<_>>()?;
        Ok(Self(Arc::new(Snapshot {
            fingerprint: Default::default(),
            definitions: Default::default(),
            signature,
            constants,
            effects,
            plan: ExecutionPlan {
                steps,
                slot_count: plan.slot_count,
                returns,
                output_ids: plan.returns,
                types: plan.values.into_iter().map(|v| v.ty).collect(),
            },
        })))
    }

    pub(super) fn lower(function: &Function) -> Result<Self> {
        let definitions = function.definitions().map_err(super::compilation)?;
        let inputs = definitions
            .inputs
            .iter()
            .cloned()
            .map(spec)
            .collect::<Result<_>>()?;
        let outputs = definitions
            .outputs
            .iter()
            .cloned()
            .map(spec)
            .collect::<Result<_>>()?;
        let frozen = Self::lower_plan(
            function.freeze().map_err(super::compilation)?,
            ProgramSignature { inputs, outputs },
            None,
        )?;
        let _ = frozen.0.definitions.set(Arc::new(definitions));
        Ok(frozen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::make_ir;

    #[test]
    fn freeze_after_text_round_trip() -> Result<()> {
        fn shared<T: Send + Sync>() {}
        shared::<FrozenProgram>();
        let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], [2, 3], &Device::Cpu)?;
        let weight = x.t()?;
        let constant = Tensor::from_slice(
            &[-0f64, f64::from_bits(0xfff8000000000001)],
            [2],
            &Device::Cpu,
        )?;
        let program = make_ir(
            |xs| {
                let x = &xs[0];
                let product = x.matmul(&x.constant(&weight)?)?;
                let y = product
                    .add(&x.scalar(-1.)?)?
                    .sum(&[1], true)?
                    .broadcast_as([2, 2])?;
                Ok(vec![
                    y.reshape([4])?,
                    x.constant(&constant)?,
                    x.sum(&[], false)?,
                ])
            },
            &[TensorSpec::of(&x)],
        )?;
        let text = program.pliron_ir(true)?;
        let ir = Function::parse(&text).map_err(crate::ir::staging::compilation)?;
        let frozen = FrozenProgram::lower(&ir)?;
        drop(ir);
        assert_eq!(frozen.inputs(), program.inputs());
        assert_eq!(frozen.output_specs(), program.output_specs());
        let expected = program.run(std::slice::from_ref(&x))?;
        drop(program);
        let actual = std::thread::spawn(move || frozen.run(&[x]))
            .join()
            .unwrap()?;
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            let bits = |t: &Tensor| -> Result<Vec<_>> {
                Ok(t.to_vec::<f64>()?.into_iter().map(f64::to_bits).collect())
            };
            assert_eq!(bits(a)?, bits(&b)?);
        }
        Ok(())
    }

    #[test]
    fn last_use_recycles_slots_and_keeps_returns_live() -> Result<()> {
        let spec = TensorSpec::new([2], DType::F64, Device::Cpu)?;
        let program = make_ir(
            |args| {
                let a = args[0].square()?;
                let b = args[0].square()?;
                let mut tail = b.add(&a)?;
                for _ in 0..128 {
                    tail = tail.sin()?;
                }
                Ok(vec![a, tail, b])
            },
            &[spec],
        )?;
        let frozen = program.freeze(true)?;
        assert_eq!(&frozen.source_indices()[..3], &[0, 2, 3]);
        assert_eq!(frozen.0.plan.slot_count, 2);
        let input = Tensor::from_slice(&[1.0f64, 2.0], [2], &Device::Cpu)?;
        let expected = program.run(std::slice::from_ref(&input))?;
        drop(program);
        let result = frozen.run(&[input])?;
        assert_eq!(result[0].id(), result[2].id());
        for (a, b) in result.iter().zip(expected) {
            assert_eq!(a.to_vec::<f64>()?, b.to_vec::<f64>()?);
        }
        let weak = result[1].weak_storage();
        drop(result);
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn constants_preserve_bits_and_concurrent_runs_have_private_slots() -> Result<()> {
        let constant =
            Tensor::from_slice(&[-0.0f32, f32::from_bits(0xffc00001)], [2], &Device::Cpu)?;
        let weak = constant.weak_storage();
        let frozen = make_ir(
            |args| {
                let x = &args[0];
                Ok(vec![x.constant(&constant)?, x.add(&x.scalar(2.0)?)?])
            },
            &[TensorSpec::new([2], DType::F32, Device::Cpu)?],
        )?
        .freeze(false)?;
        drop(constant);
        assert!(weak.upgrade().is_none());
        let workers = (0..8)
            .map(|i| {
                let frozen = frozen.clone();
                std::thread::spawn(move || -> Result<()> {
                    let input = Tensor::full(i as f32, [2], &Device::Cpu)?;
                    for _ in 0..16 {
                        let values = frozen.run(std::slice::from_ref(&input))?;
                        let bits = values[0]
                            .to_vec::<f32>()?
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>();
                        assert_eq!(bits, [0x80000000, 0xffc00001]);
                        assert_eq!(values[1].to_vec::<f32>()?, [i as f32 + 2.0; 2]);
                    }
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().unwrap()?;
        }
        Ok(())
    }

    #[test]
    fn empty_batch_and_input_errors() -> Result<()> {
        let x = Tensor::zeros([0, 2, 3], DType::F32, &Device::Cpu)?;
        let w = Tensor::ones([3, 4], DType::F32, &Device::Cpu)?;
        let program = make_ir(
            |xs| {
                let y = xs[0].matmul(&xs[1])?;
                Ok(vec![y.sum(&[0, 2], false)?, y])
            },
            &[TensorSpec::of(&x), TensorSpec::of(&w)],
        )?;
        let frozen = program.freeze(false)?;
        for args in [
            vec![],
            vec![w.clone(), x.clone()],
            vec![x.to_dtype(DType::F64)?, w.clone()],
        ] {
            assert_eq!(
                program.run(&args).unwrap_err().to_string(),
                frozen.run(&args).unwrap_err().to_string()
            );
        }
        let args = [x, w];
        let actual = frozen.run(&args)?;
        let expected = program.run(&args)?;
        assert_eq!(actual[1].dims(), [0, 2, 4]);
        assert_eq!(actual[0].to_vec::<f32>()?, expected[0].to_vec::<f32>()?);
        Ok(())
    }
}

/// A private state cursor over a shared immutable executable. Clones advance independently.
#[derive(Clone, Debug)]
pub struct StatefulProgram {
    program: FrozenProgram,
    state: Vec<Tensor>,
}

impl FrozenProgram {
    /// Bind the last N input and output leaves as loop-carried state.
    pub fn with_state(&self, initial: &[Tensor]) -> Result<StatefulProgram> {
        let n = initial.len();
        let inputs = self.inputs();
        let outputs = &self.0.signature.outputs;
        if n == 0
            || n > inputs.len()
            || n > outputs.len()
            || inputs[inputs.len() - n..] != outputs[outputs.len() - n..]
        {
            return Err(invalid(
                "expected matching nonempty trailing state signatures",
            ));
        }
        for (spec, value) in inputs[inputs.len() - n..].iter().zip(initial) {
            spec.check(value)?;
        }
        Ok(StatefulProgram {
            program: self.clone(),
            state: initial.to_vec(),
        })
    }
}

impl StatefulProgram {
    pub fn state(&self) -> &[Tensor] {
        &self.state
    }
    /// Publish all next-state leaves together after successful interpretation.
    pub fn run(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let mut args = inputs.to_vec();
        args.extend_from_slice(&self.state);
        let mut outputs = self.program.run(&args)?;
        self.state = outputs.split_off(outputs.len() - self.state.len());
        Ok(outputs)
    }
}
