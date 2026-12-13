//! Lower a verified Pliron function into immutable, context-independent bytecode.
//! Reuse the existing whole-tensor interpreter and its primitive contracts.
use super::*;
use crate::{Device, Tensor, autograd::Instruction};
use ::pliron::{
    builtin::type_interfaces::FunctionTypeInterface, linked_list::ContainsLinkedList, r#type::Typed,
};
use std::sync::Arc;

/// A verified, immutable CPU program reconstructed from Pliron SSA.
///
/// Clones share the snapshot. Each invocation owns its execution slots.
#[derive(Clone, Debug)]
pub struct FrozenProgram(Arc<Program>);

impl FrozenProgram {
    pub fn inputs(&self) -> &[TensorSpec] {
        self.0.inputs()
    }

    pub fn output_specs(&self) -> Vec<TensorSpec> {
        self.0.output_specs()
    }

    pub fn instruction_count(&self) -> usize {
        self.0.instructions().len()
    }

    /// Interpret the frozen instructions using Rivet's differentiable tensor operations.
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.0.run(inputs)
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
        let arguments: Vec<_> = block.deref(ctx).arguments().collect();
        if !arguments
            .iter()
            .map(|v| v.get_type(ctx))
            .eq(signature.arg_types())
        {
            return Err(invalid("entry arguments differ from function signature"));
        }
        let inputs = arguments
            .iter()
            .map(|v| spec(ctx, v.get_type(ctx)))
            .collect::<Result<Vec<_>>>()?;
        let mut ids: HashMap<_, _> = arguments
            .into_iter()
            .enumerate()
            .map(|(i, v)| (v, i))
            .collect();
        let mut steps = Vec::new();
        let mut outputs = None;
        for ptr in block.deref(ctx).iter(ctx) {
            let op = ptr.deref(ctx);
            let args = op
                .operands()
                .map(|value| {
                    ids.get(&value)
                        .copied()
                        .ok_or_else(|| invalid("operand outside the verified block"))
                })
                .collect::<Result<Vec<_>>>()?;
            if Operation::get_op::<ReturnOp>(ptr, ctx).is_some() {
                if !op
                    .operands()
                    .map(|v| v.get_type(ctx))
                    .eq(signature.res_types())
                {
                    return Err(invalid("return types differ from function signature"));
                }
                outputs = Some(args);
                continue;
            }
            let value = op.get_result(0);
            let result = spec(ctx, value.get_type(ctx))?;
            let primitive = decode(ctx, ptr, &result)?;
            ids.insert(value, inputs.len() + steps.len());
            steps.push(Instruction {
                op: primitive,
                args,
                spec: result,
            });
        }
        let program = Program::new(
            inputs,
            steps,
            outputs.ok_or_else(|| invalid("missing return"))?,
        );
        // Re-infer every result and check the reconstructed use counts.
        program.validate()?;
        Ok(FrozenProgram(Arc::new(program)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::make_ir;
    use ::pliron::{irfmt::parsers::spaced, parsable::parse_from_str};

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
