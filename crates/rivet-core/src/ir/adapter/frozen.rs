//! Lower the device-independent slot plan into a Rivet tensor interpreter.
use super::{Primitive, TensorSpec, attributes, compilation};
use crate::{DType, Device, Error, Result, Tensor, ir::ProgramEffect};
use rivet_ir::{Element, Function, Op, TensorType};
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
    definitions: std::sync::OnceLock<Arc<rivet_ir::ExecutionPlan>>,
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
    /// Process-local structural hash. Cache lookup also compares definitions.
    pub fn fingerprint(&self) -> Result<u64> {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let definitions = self.definitions()?;
        Ok(*self.0.fingerprint.get_or_init(|| {
            let mut h = DefaultHasher::new();
            definitions.hash(&mut h);
            h.finish()
        }))
    }

    /// Reconstruct the portable tensor dialect for backend inspection.
    pub fn pliron_ir(&self) -> Result<String> {
        let plan = self.definitions()?;
        let mut builder = rivet_ir::Builder::new(plan.inputs.clone(), plan.outputs.clone());
        for step in &plan.steps {
            builder
                .push(
                    step.source,
                    step.op.clone(),
                    &step.args,
                    step.result.clone(),
                )
                .map_err(compilation)?;
        }
        Ok(builder.finish(&plan.returns).map_err(compilation)?.text())
    }
    pub(super) fn export(&self, program: &crate::ir::Program) -> Result<Self> {
        if self.0.definitions.get().is_none() {
            let defs = super::regions::body(program)?;
            let _ = self.0.definitions.set(Arc::new(defs));
        }
        Ok(self.clone())
    }
    pub(in crate::ir) fn definitions(&self) -> Result<&Arc<rivet_ir::ExecutionPlan>> {
        self.0
            .definitions
            .get()
            .ok_or_else(|| invalid("live trace has no portable definitions"))
    }
    pub(in crate::ir) fn projection(&self) -> Result<crate::ir::Program> {
        super::regions::restore(self.definitions()?.as_ref().clone())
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
        self.0.plan.steps.iter().map(|step| step.source).collect()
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

pub(super) fn spec(ty: TensorType) -> Result<TensorSpec> {
    let dtype = match ty.element {
        Element::F32 => DType::F32,
        Element::F64 => DType::F64,
    };
    TensorSpec::new(ty.dims, dtype, Device::Cpu)
}

pub(super) fn decode(op: Op, result: &TensorSpec) -> Result<Primitive> {
    Ok(match op {
        Op::Region(kind, bodies) => super::regions::decode(kind, bodies, result)?,
        Op::Bound => return Err(invalid("runtime binding requires its source trace")),
        Op::Add => Primitive::Add,
        Op::Mul => Primitive::Mul,
        Op::Sin => Primitive::Sin,
        Op::Cos => Primitive::Cos,
        Op::Sub => Primitive::Sub,
        Op::Div => Primitive::Div,
        Op::Pow => Primitive::Pow,
        Op::Atan2 => Primitive::Atan2,
        Op::Hypot => Primitive::Hypot,
        Op::Neg => Primitive::Neg,
        Op::Exp => Primitive::Exp,
        Op::Log => Primitive::Log,
        Op::Tanh => Primitive::Tanh,
        Op::Sqrt => Primitive::Sqrt,
        Op::Sigmoid => Primitive::Sigmoid,
        Op::Less => Primitive::Less,
        Op::LoopGuard => Primitive::LoopGuard,
        Op::LoopIndex => Primitive::LoopIndex,
        Op::StopGradient => Primitive::StopGradient,
        Op::Matmul => Primitive::Matmul,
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
                _ => return Err(invalid("invalid constant type")),
            };
            Primitive::Constant(value)
        }
        Op::Scalar(bits) => Primitive::Scalar(f64::from_bits(bits), result.dtype),
        Op::Powf(bits) => Primitive::Powf(f64::from_bits(bits)),
        Op::Permute(order) => Primitive::Permute(order),
        Op::Mean(axes, keep) => Primitive::Mean(axes, keep),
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
    })
}

impl FrozenProgram {
    pub(in crate::ir) fn from_projection(program: &crate::ir::Program) -> Result<Self> {
        let trace = super::trace::Trace::copy_of(program)?;
        let (function, _) = trace.finish_function(program.outputs())?;
        Self::bind_trace(&function, program)
    }

    pub(super) fn bind_trace(function: &Function, program: &crate::ir::Program) -> Result<Self> {
        let plan = function.freeze().map_err(compilation)?;
        let signature = ProgramSignature {
            inputs: program.inputs().to_vec(),
            outputs: program.output_specs(),
        };
        let mut constants = ConstantPool::default();
        let mut steps = Vec::with_capacity(plan.steps.len());
        for step in plan.steps {
            let instruction = &program.instructions()[step.source];
            let opcode = Opcode::lower(instruction.op.clone(), &step.args, &mut constants)?;
            steps.push(Step {
                opcode,
                source: step.source,
                result: instruction.spec.clone(),
                destination: step.destination,
                release: step.release,
            });
        }
        Ok(Self(Arc::new(Snapshot {
            fingerprint: Default::default(),
            definitions: Default::default(),
            signature,
            constants,
            effects: program.effects(),
            plan: ExecutionPlan {
                steps,
                slot_count: plan.slot_count,
                returns: plan.returns,
            },
        })))
    }

    pub(super) fn lower(function: &Function) -> Result<Self> {
        let plan = function.freeze().map_err(compilation)?;
        let inputs = plan
            .inputs
            .into_iter()
            .map(spec)
            .collect::<Result<Vec<_>>>()?;
        let outputs = plan
            .outputs
            .into_iter()
            .map(spec)
            .collect::<Result<Vec<_>>>()?;
        let signature = ProgramSignature { inputs, outputs };
        let mut constants = ConstantPool::default();
        let mut slots = signature.inputs.clone();
        let mut steps = Vec::with_capacity(plan.steps.len());
        let mut effects = Vec::new();
        for rivet_ir::Step {
            op,
            args,
            result,
            source,
            destination,
            release,
        } in plan.steps
        {
            let result = spec(result)?;
            let primitive = decode(op, &result)?;
            let operands = args.iter().map(|&slot| &slots[slot]).collect::<Vec<_>>();
            let inferred = primitive.infer(&operands).map_err(|error| {
                Error::Compilation(format!(
                    "Pliron instruction {source} ({}): {error}",
                    primitive.name()
                ))
            })?;
            if inferred != result {
                return Err(Error::Compilation(format!(
                    "Pliron instruction {source} ({}): expected {inferred:?}, got {result:?}",
                    primitive.name()
                )));
            }
            primitive.collect_effects(&mut vec![source], &mut effects);
            let opcode = Opcode::lower(primitive, &args, &mut constants)?;
            if let Some(slot) = destination {
                if slot == slots.len() {
                    slots.push(result.clone());
                } else {
                    slots[slot] = result.clone();
                }
            }
            steps.push(Step {
                opcode,
                source,
                result,
                destination,
                release,
            });
        }
        let plan = ExecutionPlan {
            steps,
            slot_count: plan.slot_count,
            returns: plan.returns,
        };
        Ok(FrozenProgram(Arc::new(Snapshot {
            fingerprint: Default::default(),
            definitions: Arc::new(function.definitions().map_err(compilation)?).into(),
            signature,
            constants,
            plan,
            effects,
        })))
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
        let ir = Function::parse(&text).map_err(compilation)?;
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
