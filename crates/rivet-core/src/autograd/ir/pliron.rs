//! Single-block CPU tensor dialect and task-local Pliron import.
mod attributes;
mod frozen;
#[cfg(test)]
mod parity;
use super::{Primitive, Program, TensorSpec};
use crate::{DType, Error, Result};
use ::pliron::{
    builtin::{
        op_interfaces::{
            IsTerminatorInterface, NOpdsInterface, NResultsInterface, OneResultInterface,
            SameOperandsAndResultType, SameOperandsType, SameResultsType,
        },
        ops::FuncOp,
        types::{FP32Type, FP64Type, FunctionType},
    },
    context::{Context, Ptr},
    derive::{pliron_attr, pliron_op, pliron_type},
    ident,
    op::Op,
    operation::{Operation, verify_operation},
    pass::{AnalysisManager, Pass, PassResult, Passes},
    printable::Printable,
    r#type::TypeHandle,
    value::Value,
};
pub use frozen::FrozenProgram;
use std::collections::HashMap;

#[pliron_type(
    name = "rivet.tensor",
    format = "`<` $element ` [` vec($dims, CharSpace(`,`)) ` ]>`",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TensorType {
    element: TypeHandle,
    dims: Vec<usize>,
}

#[pliron_attr(
    name = "rivet.bits",
    format = "`[` vec($0, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, PartialEq, Debug, Hash)]
struct Bits(Vec<u64>);

#[pliron_attr(name = "rivet.source", format = "$0", verifier = "succ")]
#[derive(Clone, PartialEq, Debug, Hash)]
struct SourceIndex(usize);

#[pliron_attr(
    name = "rivet.axes",
    format = "`[` vec($dims, CharSpace(`,`)) `]` `:` $keep",
    verifier = "succ"
)]
#[derive(Clone, PartialEq, Debug, Hash)]
struct Axes {
    dims: Vec<usize>,
    keep: bool,
}

macro_rules! tensor_op {
    ($operation:ident, $name:literal, $arity:literal $(, $interface:ident)*) => {
        #[pliron_op(name = $name, format, interfaces = [NOpdsInterface<$arity>, OneResultInterface $(, $interface)*], verifier = "succ")]
        struct $operation;
    };
}

tensor_op!(ConstantOp, "rivet.constant", 0);
tensor_op!(ScalarOp, "rivet.scalar", 0);
tensor_op!(AddOp, "rivet.add", 2);
tensor_op!(MulOp, "rivet.mul", 2);
tensor_op!(
    SinOp,
    "rivet.sin",
    1,
    SameOperandsType,
    SameResultsType,
    SameOperandsAndResultType
);
tensor_op!(
    CosOp,
    "rivet.cos",
    1,
    SameOperandsType,
    SameResultsType,
    SameOperandsAndResultType
);
tensor_op!(SubOp, "rivet.sub", 2);
tensor_op!(DivOp, "rivet.div", 2);
tensor_op!(PowOp, "rivet.pow", 2);
tensor_op!(Atan2Op, "rivet.atan2", 2);
tensor_op!(HypotOp, "rivet.hypot", 2);
tensor_op!(NegOp, "rivet.neg", 1);
tensor_op!(ExpOp, "rivet.exp", 1);
tensor_op!(LogOp, "rivet.log", 1);
tensor_op!(TanhOp, "rivet.tanh", 1);
tensor_op!(SqrtOp, "rivet.sqrt", 1);
tensor_op!(SigmoidOp, "rivet.sigmoid", 1);
tensor_op!(LessOp, "rivet.lt", 2);
tensor_op!(LoopGuardOp, "rivet.loop_guard", 2);
tensor_op!(LoopIndexOp, "rivet.loop_index", 1);
tensor_op!(StopGradientOp, "rivet.stop_gradient", 1);
tensor_op!(IndexOp, "rivet.index", 1);
tensor_op!(IndexedAddOp, "rivet.indexed_add", 2);
tensor_op!(SpecialOp, "rivet.special", 1);
tensor_op!(PowfOp, "rivet.powf", 1);
tensor_op!(MeanOp, "rivet.mean", 1);
tensor_op!(PermuteOp, "rivet.permute", 1);
tensor_op!(CastOp, "rivet.cast", 1);
tensor_op!(RandomOp, "rivet.random", 0);
tensor_op!(SumOp, "rivet.sum", 1);
tensor_op!(ReshapeOp, "rivet.reshape", 1);
tensor_op!(BroadcastOp, "rivet.broadcast", 1);
tensor_op!(MatmulOp, "rivet.matmul", 2);

#[pliron_op(
    name = "rivet.return",
    format,
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ"
)]
struct ReturnOp;

fn tensor_type(ctx: &mut Context, spec: &TensorSpec) -> Result<TypeHandle> {
    if !spec.device.is_cpu() {
        return Err(Error::Compilation(
            "Pliron requires CPU tensor inputs".into(),
        ));
    }
    let element = match spec.dtype {
        DType::F32 => FP32Type::get(ctx).into(),
        DType::F64 => FP64Type::get(ctx).into(),
        dtype => {
            return Err(Error::UnsupportedDTypeForOp {
                op: "pliron_ir",
                dtype,
            });
        }
    };
    Ok(TensorType::get(ctx, element, spec.shape.dims().to_vec()).into())
}

struct Function {
    ctx: Context,
    root: Ptr<Operation>,
}

impl Function {
    fn import(program: &Program) -> Result<Self> {
        program.validate()?;
        let mut ctx = Context::new();
        let inputs = program
            .inputs()
            .iter()
            .map(|spec| tensor_type(&mut ctx, spec))
            .collect::<Result<Vec<_>>>()?;
        let outputs = program
            .output_specs()
            .iter()
            .map(|spec| tensor_type(&mut ctx, spec))
            .collect::<Result<Vec<_>>>()?;
        let signature = FunctionType::get(&ctx, inputs, outputs);
        let function = FuncOp::new(&mut ctx, ident!("main"), signature);
        let block = function.get_entry_block(&ctx);
        // This translation table never escapes the importing context.
        let mut values: Vec<Value> = (0..program.inputs().len())
            .map(|index| block.deref(&ctx).get_argument(index))
            .collect();
        for (index, step) in program.instructions().iter().enumerate() {
            let diagnostic = |reason: &str| {
                Error::Compilation(format!(
                    "Pliron instruction {index} ({}): {reason}",
                    step.op.name()
                ))
            };
            let info = match step.op {
                Primitive::Constant(_) => ConstantOp::get_concrete_op_info(),
                Primitive::Scalar(..) => ScalarOp::get_concrete_op_info(),
                Primitive::Sum(..) => SumOp::get_concrete_op_info(),
                Primitive::Reshape(_) => ReshapeOp::get_concrete_op_info(),
                Primitive::Broadcast(_) => BroadcastOp::get_concrete_op_info(),
                Primitive::Matmul => MatmulOp::get_concrete_op_info(),
                Primitive::Add => AddOp::get_concrete_op_info(),
                Primitive::Mul => MulOp::get_concrete_op_info(),
                Primitive::Sin => SinOp::get_concrete_op_info(),
                Primitive::Cos => CosOp::get_concrete_op_info(),
                Primitive::Sub => SubOp::get_concrete_op_info(),
                Primitive::Div => DivOp::get_concrete_op_info(),
                Primitive::Pow => PowOp::get_concrete_op_info(),
                Primitive::Atan2 => Atan2Op::get_concrete_op_info(),
                Primitive::Hypot => HypotOp::get_concrete_op_info(),
                Primitive::Neg => NegOp::get_concrete_op_info(),
                Primitive::Exp => ExpOp::get_concrete_op_info(),
                Primitive::Log => LogOp::get_concrete_op_info(),
                Primitive::Tanh => TanhOp::get_concrete_op_info(),
                Primitive::Sqrt => SqrtOp::get_concrete_op_info(),
                Primitive::Sigmoid => SigmoidOp::get_concrete_op_info(),
                Primitive::Less => LessOp::get_concrete_op_info(),
                Primitive::LoopGuard => LoopGuardOp::get_concrete_op_info(),
                Primitive::LoopIndex => LoopIndexOp::get_concrete_op_info(),
                Primitive::StopGradient => StopGradientOp::get_concrete_op_info(),
                Primitive::Index(..) => IndexOp::get_concrete_op_info(),
                Primitive::IndexedAdd(..) => IndexedAddOp::get_concrete_op_info(),
                Primitive::Special(..) => SpecialOp::get_concrete_op_info(),
                Primitive::Powf(..) => PowfOp::get_concrete_op_info(),
                Primitive::Mean(..) => MeanOp::get_concrete_op_info(),
                Primitive::Permute(..) => PermuteOp::get_concrete_op_info(),
                Primitive::Cast(..) => CastOp::get_concrete_op_info(),
                Primitive::Random(..) => RandomOp::get_concrete_op_info(),
                Primitive::Remat(_) | Primitive::Branch(_) | Primitive::Custom(_) => {
                    return Err(diagnostic("regions and custom rules require M5"));
                }
            };
            let operands = step.args.iter().map(|&arg| values[arg]).collect();
            let ty = tensor_type(&mut ctx, &step.spec)?;
            let op = Operation::new(&mut ctx, info, vec![ty], operands, vec![], 0);
            op.deref_mut(&ctx)
                .attributes
                .set(ident!("source"), SourceIndex(index));
            match &step.op {
                Primitive::Sum(dims, keep) | Primitive::Mean(dims, keep) => {
                    op.deref_mut(&ctx).attributes.set(
                        ident!("axes"),
                        Axes {
                            dims: dims.clone(),
                            keep: *keep,
                        },
                    )
                }
                Primitive::Scalar(value, _) | Primitive::Powf(value) => op
                    .deref_mut(&ctx)
                    .attributes
                    .set(ident!("bits"), Bits(vec![value.to_bits()])),
                Primitive::Special(kind) => {
                    attributes::encode_special(&mut op.deref_mut(&ctx).attributes, *kind)
                }
                Primitive::Random(draw) => {
                    attributes::encode_draw(&mut op.deref_mut(&ctx).attributes, draw)
                }
                Primitive::Index(action) | Primitive::IndexedAdd(action) => {
                    attributes::encode_index(&mut op.deref_mut(&ctx).attributes, action)?
                }
                Primitive::Permute(order) => op.deref_mut(&ctx).attributes.set(
                    ident!("axes"),
                    Axes {
                        dims: order.clone(),
                        keep: false,
                    },
                ),
                Primitive::Constant(value) => {
                    let bits = match value.dtype() {
                        DType::F32 => value
                            .to_vec::<f32>()?
                            .into_iter()
                            .map(|x| u64::from(x.to_bits()))
                            .collect(),
                        DType::F64 => value
                            .to_vec::<f64>()?
                            .into_iter()
                            .map(f64::to_bits)
                            .collect(),
                        _ => return Err(diagnostic("invalid constant type")),
                    };
                    op.deref_mut(&ctx)
                        .attributes
                        .set(ident!("bits"), Bits(bits));
                }
                _ => {}
            }
            op.insert_at_back(block, &ctx);
            values.push(op.deref(&ctx).get_result(0));
        }
        let results = program
            .outputs()
            .iter()
            .map(|&index| values[index])
            .collect();
        Operation::new(
            &mut ctx,
            ReturnOp::get_concrete_op_info(),
            vec![],
            results,
            vec![],
            0,
        )
        .insert_at_back(block, &ctx);
        let ir = Self {
            ctx,
            root: function.get_operation(),
        };
        Ok(ir)
    }

    fn verify(&self) -> Result<FrozenProgram> {
        verify_operation(self.root, &self.ctx)
            .map_err(|error| Error::Compilation(error.disp(&self.ctx).to_string()))?;
        self.freeze()
    }

    fn eliminate_duplicates(&mut self, analyses: &mut AnalysisManager) -> Result<FrozenProgram> {
        let mut passes = Passes::default();
        passes.add_pass(EliminateDuplicates);
        passes
            .run(self.root, &mut self.ctx, analyses)
            .map_err(|error| Error::Compilation(error.disp(&self.ctx).to_string()))?;
        self.verify()
    }
}

struct EliminateDuplicates;

impl Pass for EliminateDuplicates {
    fn name(&self) -> &str {
        "rivet-cse"
    }

    // Only the four pure, attribute-free, single-result operations above
    // participate. Operand order is significant, including for floating point.
    fn run(
        &mut self,
        root: Ptr<Operation>,
        ctx: &mut Context,
        _: &mut AnalysisManager,
    ) -> ::pliron::result::Result<PassResult> {
        use ::pliron::linked_list::ContainsLinkedList;
        let mut change = PassResult::default();
        let Some(func) = Operation::get_op::<FuncOp>(root, ctx) else {
            return Ok(change);
        };
        let block = func.get_entry_block(ctx);
        let ops: Vec<_> = block.deref(ctx).iter(ctx).collect();
        let mut seen = HashMap::new();
        for op in ops {
            if Operation::get_op::<AddOp>(op, ctx).is_none()
                && Operation::get_op::<MulOp>(op, ctx).is_none()
                && Operation::get_op::<SinOp>(op, ctx).is_none()
                && Operation::get_op::<CosOp>(op, ctx).is_none()
            {
                continue;
            }
            let operands: Vec<_> = op.deref(ctx).operands().collect();
            let key = (Operation::get_opid(op, ctx), operands);
            let result = op.deref(ctx).get_result(0);
            if let Some(previous) = seen.get(&key) {
                result.replace_all_uses_with(ctx, previous);
                Operation::erase(op, ctx);
                change.ir_changed = true.into();
            } else {
                seen.insert(key, result);
            }
        }
        Ok(change)
    }
}

impl Program {
    fn prepare_pliron(&self, cse: bool) -> Result<(Function, FrozenProgram)> {
        let mut ir = Function::import(self)?;
        let mut frozen = ir.verify()?;
        if cse {
            frozen = ir.eliminate_duplicates(&mut AnalysisManager::default())?;
        }
        Ok((ir, frozen))
    }

    /// Export the verified static CPU F32/F64 program in Pliron diagnostic syntax.
    pub fn pliron_ir(&self, cse: bool) -> Result<String> {
        let (ir, _) = self.prepare_pliron(cse)?;
        Ok(ir.root.deref(&ir.ctx).disp(&ir.ctx).to_string())
    }

    /// Import into Pliron and freeze the verified SSA for reference execution.
    pub fn freeze(&self, cse: bool) -> Result<FrozenProgram> {
        Ok(self.prepare_pliron(cse)?.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, autograd::make_ir};
    use ::pliron::{
        irfmt::parsers::spaced, linked_list::ContainsLinkedList, parsable::parse_from_str,
        pass::Analysis,
    };

    struct Size(usize);
    impl Analysis for Size {
        fn name(&self) -> &str {
            "operation count"
        }
        fn compute(
            root: Ptr<Operation>,
            ctx: &Context,
            _: &mut AnalysisManager,
        ) -> ::pliron::result::Result<Self> {
            let func = Operation::get_op::<FuncOp>(root, ctx).expect("function");
            Ok(Self(func.get_entry_block(ctx).deref(ctx).iter(ctx).count()))
        }
    }

    #[test]
    fn verifier_rejects_inconsistent_operands_without_mutating_source() -> Result<()> {
        let inputs = [
            TensorSpec::new([3], DType::F32, Device::Cpu)?,
            TensorSpec::new([3], DType::F64, Device::Cpu)?,
        ];
        let program = make_ir(|args| Ok(vec![args[0].add(&args[0])?]), &inputs)?;
        let ir = Function::import(&program)?;
        let func = Operation::get_op::<FuncOp>(ir.root, &ir.ctx).unwrap();
        let block = func.get_entry_block(&ir.ctx);
        let add = block.deref(&ir.ctx).iter(&ir.ctx).next().unwrap();
        let other = block.deref(&ir.ctx).get_argument(1);
        Operation::replace_operand(add, &ir.ctx, 1, other);
        assert!(ir.verify().is_err());
        assert!(program.pliron_ir(false)?.contains("rivet.add"));
        Ok(())
    }

    #[test]
    fn foreign_expression_cannot_enter_import() -> Result<()> {
        let inputs = [TensorSpec::new([2], DType::F32, Device::Cpu)?];
        let mut foreign = None;
        make_ir(
            |xs| {
                foreign = Some(xs[0].clone());
                Ok(vec![xs[0].clone()])
            },
            &inputs,
        )?;
        let captured = foreign.expect("captured expression");
        assert!(make_ir(|xs| Ok(vec![xs[0].add(&captured)?]), &inputs).is_err());
        Ok(())
    }

    #[test]
    fn round_trip_and_invalidate() -> Result<()> {
        fn send<T: Send>() {}
        send::<Context>();
        for shape in [vec![], vec![2, 0, 3]] {
            let spec = TensorSpec::new(shape, DType::F32, Device::Cpu)?;
            let program = make_ir(
                |args| {
                    let a = args[0].mul(&args[0])?;
                    let b = args[0].mul(&args[0])?;
                    Ok(vec![a.add(&b.sin()?)?, b.clone(), b])
                },
                &[spec],
            )?;
            let mut ir = Function::import(&program)?;
            let mut analyses = AnalysisManager::default();
            assert_eq!(
                analyses.get_analysis::<Size>(ir.root, &ir.ctx).unwrap().0,
                5
            );
            ir.eliminate_duplicates(&mut analyses)?;
            assert!(analyses.try_get_analysis::<Size>(ir.root).is_none());
            assert_eq!(
                analyses.get_analysis::<Size>(ir.root, &ir.ctx).unwrap().0,
                4
            );
            let text = program.pliron_ir(true)?;
            let mut fresh = Context::new();
            let parsed = parse_from_str(spaced(Operation::top_level_parser()), &mut fresh, &text)
                .unwrap_or_else(|e| panic!("{text}: {}", e.disp(&fresh)));
            verify_operation(parsed, &fresh).unwrap();
            let func = Operation::get_op::<FuncOp>(parsed, &fresh).unwrap();
            let block = func.get_entry_block(&fresh);
            let ops: Vec<_> = block.deref(&fresh).iter(&fresh).collect();
            let product = ops[0].deref(&fresh).get_result(0);
            assert_eq!(product.num_uses(&fresh), 4);
            assert_eq!(program.pliron_ir(false)?.matches("rivet.mul").count(), 2);
        }
        Ok(())
    }
}
