//! Verify and lower Pliron SSA into a context-independent reference plan.
use super::{
    AddOp, Atan2Op, Axes, Bits, BroadcastOp, CastOp, ConstantOp, CosOp, DivOp, ExpOp, Function,
    HypotOp, IndexOp, IndexedAddOp, LessOp, LogOp, LoopGuardOp, LoopIndexOp, MatmulOp, MeanOp,
    MulOp, NegOp, PermuteOp, PowOp, PowfOp, Primitive, RandomOp, ReshapeOp, ReturnOp, ScalarOp,
    SigmoidOp, SinOp, SourceIndex, SpecialOp, SqrtOp, StopGradientOp, SubOp, SumOp, TanhOp,
    TensorSpec, TensorType, attributes,
};
use crate::{DType, Device, Error, Result, Tensor, autograd::ProgramEffect};
use ::pliron::{
    builtin::{
        ops::FuncOp,
        type_interfaces::FunctionTypeInterface,
        types::{FP32Type, FP64Type, FunctionType},
    },
    context::{Context, Ptr},
    ident,
    linked_list::ContainsLinkedList,
    operation::Operation,
    r#type::{TypeHandle, Typed},
    value::Value,
};
use std::{collections::HashMap, sync::Arc};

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

fn spec(ctx: &Context, handle: TypeHandle) -> Result<TensorSpec> {
    let ty = handle.deref(ctx);
    let tensor = ty
        .downcast_ref::<TensorType>()
        .ok_or_else(|| invalid("expected rivet.tensor"))?;
    let element = tensor.element.deref(ctx);
    let dtype = if element.is::<FP32Type>() {
        DType::F32
    } else if element.is::<FP64Type>() {
        DType::F64
    } else {
        return Err(invalid("expected an F32 or F64 element type"));
    };
    TensorSpec::new(tensor.dims.clone(), dtype, Device::Cpu)
}

fn decode(ctx: &Context, op: Ptr<Operation>, result: &TensorSpec) -> Result<Primitive> {
    let operation = op.deref(ctx);
    let attributes = &operation.attributes;
    if Operation::get_op::<ConstantOp>(op, ctx).is_some() {
        let bits = &attributes
            .get::<Bits>(&ident!("bits"))
            .ok_or_else(|| invalid("missing constant bits"))?
            .0;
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
        return Ok(Primitive::Constant(value));
    }
    if Operation::get_op::<ScalarOp>(op, ctx).is_some() {
        let bits = &attributes
            .get::<Bits>(&ident!("bits"))
            .ok_or_else(|| invalid("missing scalar bits"))?
            .0;
        let [bits] = bits.as_slice() else {
            return Err(invalid("expected one scalar literal"));
        };
        return Ok(Primitive::Scalar(f64::from_bits(*bits), result.dtype));
    }
    if Operation::get_op::<SpecialOp>(op, ctx).is_some() {
        return Ok(Primitive::Special(attributes::decode_special(attributes)?));
    }
    if Operation::get_op::<RandomOp>(op, ctx).is_some() {
        return Ok(Primitive::Random(attributes::decode_draw(
            attributes, result,
        )?));
    }
    if Operation::get_op::<IndexOp>(op, ctx).is_some() {
        return Ok(Primitive::Index(attributes::decode_index(attributes)?));
    }
    if Operation::get_op::<IndexedAddOp>(op, ctx).is_some() {
        return Ok(Primitive::IndexedAdd(attributes::decode_index(attributes)?));
    }
    if Operation::get_op::<CastOp>(op, ctx).is_some() {
        return Ok(Primitive::Cast(result.dtype));
    }
    if Operation::get_op::<PowfOp>(op, ctx).is_some() {
        let &[exponent] = attributes::bits(attributes)? else {
            return Err(invalid("expected one exponent"));
        };
        return Ok(Primitive::Powf(f64::from_bits(exponent)));
    }
    if Operation::get_op::<PermuteOp>(op, ctx).is_some() {
        let axes = attributes
            .get::<Axes>(&ident!("axes"))
            .ok_or_else(|| invalid("missing permutation"))?;
        return Ok(Primitive::Permute(axes.dims.clone()));
    }
    if Operation::get_op::<MeanOp>(op, ctx).is_some() {
        let axes = attributes
            .get::<Axes>(&ident!("axes"))
            .ok_or_else(|| invalid("missing mean axes"))?;
        return Ok(Primitive::Mean(axes.dims.clone(), axes.keep));
    }
    if Operation::get_op::<SubOp>(op, ctx).is_some() {
        return Ok(Primitive::Sub);
    }
    if Operation::get_op::<DivOp>(op, ctx).is_some() {
        return Ok(Primitive::Div);
    }
    if Operation::get_op::<PowOp>(op, ctx).is_some() {
        return Ok(Primitive::Pow);
    }
    if Operation::get_op::<Atan2Op>(op, ctx).is_some() {
        return Ok(Primitive::Atan2);
    }
    if Operation::get_op::<HypotOp>(op, ctx).is_some() {
        return Ok(Primitive::Hypot);
    }
    if Operation::get_op::<NegOp>(op, ctx).is_some() {
        return Ok(Primitive::Neg);
    }
    if Operation::get_op::<ExpOp>(op, ctx).is_some() {
        return Ok(Primitive::Exp);
    }
    if Operation::get_op::<LogOp>(op, ctx).is_some() {
        return Ok(Primitive::Log);
    }
    if Operation::get_op::<TanhOp>(op, ctx).is_some() {
        return Ok(Primitive::Tanh);
    }
    if Operation::get_op::<SqrtOp>(op, ctx).is_some() {
        return Ok(Primitive::Sqrt);
    }
    if Operation::get_op::<SigmoidOp>(op, ctx).is_some() {
        return Ok(Primitive::Sigmoid);
    }
    if Operation::get_op::<LessOp>(op, ctx).is_some() {
        return Ok(Primitive::Less);
    }
    if Operation::get_op::<LoopGuardOp>(op, ctx).is_some() {
        return Ok(Primitive::LoopGuard);
    }
    if Operation::get_op::<LoopIndexOp>(op, ctx).is_some() {
        return Ok(Primitive::LoopIndex);
    }
    if Operation::get_op::<StopGradientOp>(op, ctx).is_some() {
        return Ok(Primitive::StopGradient);
    }
    if Operation::get_op::<SumOp>(op, ctx).is_some() {
        let axes = attributes
            .get::<Axes>(&ident!("axes"))
            .ok_or_else(|| invalid("missing sum axes"))?;
        return Ok(Primitive::Sum(axes.dims.clone(), axes.keep));
    }
    if Operation::get_op::<BroadcastOp>(op, ctx).is_some() {
        return Ok(Primitive::Broadcast(result.shape.clone()));
    }
    if Operation::get_op::<ReshapeOp>(op, ctx).is_some() {
        return Ok(Primitive::Reshape(result.shape.clone()));
    }
    if Operation::get_op::<MatmulOp>(op, ctx).is_some() {
        return Ok(Primitive::Matmul);
    }
    if Operation::get_op::<AddOp>(op, ctx).is_some() {
        return Ok(Primitive::Add);
    }
    if Operation::get_op::<MulOp>(op, ctx).is_some() {
        return Ok(Primitive::Mul);
    }
    if Operation::get_op::<SinOp>(op, ctx).is_some() {
        return Ok(Primitive::Sin);
    }
    if Operation::get_op::<CosOp>(op, ctx).is_some() {
        return Ok(Primitive::Cos);
    }
    Err(invalid("unknown tensor operation"))
}

// Slot lifetimes are computed once, while Pliron still owns the use chains.
struct Binding {
    slot: usize,
    remaining: usize,
}

impl Function {
    pub(super) fn freeze(&self) -> Result<FrozenProgram> {
        let ctx = &self.ctx;
        let func = Operation::get_op::<FuncOp>(self.root, ctx)
            .ok_or_else(|| invalid("expected function"))?;
        let ty = func.get_type(ctx).deref(ctx);
        let signature = ty
            .downcast_ref::<FunctionType>()
            .ok_or_else(|| invalid("expected function type"))?;
        let block = func.get_entry_block(ctx);
        let block = block.deref(ctx);
        if !block
            .arguments()
            .map(|v| v.get_type(ctx))
            .eq(signature.arg_types())
        {
            return Err(invalid("entry arguments differ from function signature"));
        }
        let inputs = block
            .arguments()
            .map(|v| spec(ctx, v.get_type(ctx)))
            .collect::<Result<Vec<_>>>()?;
        let result_types = signature.res_types();
        let outputs = result_types
            .iter()
            .map(|&ty| spec(ctx, ty))
            .collect::<Result<Vec<_>>>()?;
        let signature = ProgramSignature { inputs, outputs };
        let mut constants = ConstantPool::default();
        let mut slots = signature.inputs.clone();
        let mut free = Vec::new();
        let mut bindings = HashMap::<Value, Binding>::new();
        for (slot, value) in block.arguments().enumerate() {
            let remaining = value.num_uses(ctx);
            if remaining == 0 {
                free.push(slot);
            }
            bindings.insert(value, Binding { slot, remaining });
        }
        let mut steps = Vec::new();
        let mut effects = Vec::new();
        let mut returns = None;
        for ptr in block.iter(ctx) {
            let op = ptr.deref(ctx);
            if Operation::get_op::<ReturnOp>(ptr, ctx).is_some() {
                if !op
                    .operands()
                    .map(|v| v.get_type(ctx))
                    .eq(result_types.iter().copied())
                {
                    return Err(invalid("return types differ from function signature"));
                }
                // A return counts as a use, keeping the slot live through execution.
                returns = Some(
                    op.operands()
                        .map(|value| {
                            bindings
                                .get(&value)
                                .map(|binding| binding.slot)
                                .ok_or_else(|| invalid("undefined return value"))
                        })
                        .collect::<Result<Vec<_>>>()?,
                );
                continue;
            }
            let source = op
                .attributes
                .get::<SourceIndex>(&ident!("source"))
                .ok_or_else(|| invalid("missing instruction source"))?
                .0;
            let value = op.get_result(0);
            let result = spec(ctx, value.get_type(ctx))?;
            let primitive = decode(ctx, ptr, &result)?;
            let mut args = Vec::with_capacity(op.get_num_operands());
            let mut release = Vec::new();
            for operand in op.operands() {
                let binding = bindings
                    .get_mut(&operand)
                    .ok_or_else(|| invalid("operand outside the verified block"))?;
                args.push(binding.slot);
                binding.remaining = binding
                    .remaining
                    .checked_sub(1)
                    .ok_or_else(|| invalid("inconsistent Pliron use count"))?;
                if binding.remaining == 0 {
                    release.push(binding.slot);
                }
            }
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
            if let Some(effect) = primitive.local_effect(&[source]) {
                effects.push(effect);
            }
            let opcode = Opcode::lower(primitive, &args, &mut constants)?;
            // All operands are read before the result is assigned, so its
            // destination can reuse an operand whose final use is this step.
            free.extend(release.iter().copied());
            let remaining = value.num_uses(ctx);
            let destination = if remaining == 0 {
                None
            } else {
                let slot = if let Some(slot) = free.pop() {
                    slots[slot] = result.clone();
                    slot
                } else {
                    slots.push(result.clone());
                    slots.len() - 1
                };
                bindings.insert(value, Binding { slot, remaining });
                Some(slot)
            };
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
            slot_count: slots.len(),
            returns: returns.ok_or_else(|| invalid("missing return"))?,
        };
        Ok(FrozenProgram(Arc::new(Snapshot {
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
    use crate::autograd::make_ir;
    use ::pliron::{irfmt::parsers::spaced, parsable::parse_from_str, printable::Printable};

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
        let mut ctx = Context::new();
        let root = parse_from_str(spaced(Operation::top_level_parser()), &mut ctx, &text)
            .unwrap_or_else(|e| panic!("{text}: {}", e.disp(&ctx)));
        let frozen = Function { ctx, root }.verify()?;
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
