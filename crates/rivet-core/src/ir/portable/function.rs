use crate::ir::portable::{
    Element, IrError, Op, Result, TensorType,
    dialect::{ArrayType, ReturnOp},
};
use pliron::{
    builtin::{
        ops::FuncOp,
        types::{FP32Type, FP64Type, FunctionType},
    },
    context::{Context, Ptr},
    ident,
    op::Op as PlironOp,
    operation::{Operation, verify_operation},
    pass::{AnalysisManager, Pass, PassResult, Passes},
    printable::Printable,
    r#type::TypeHandle,
    value::Value,
};
use std::collections::HashMap;

pub(crate) fn tensor_type(ctx: &mut Context, spec: TensorType) -> TypeHandle {
    use pliron::builtin::types::{BF16Type, FP16Type, IntegerType, Signedness::*};
    let element = match spec.element {
        Element::Bool => IntegerType::get(ctx, 1, Signless).into(),
        Element::U8 => IntegerType::get(ctx, 8, Unsigned).into(),
        Element::U32 => IntegerType::get(ctx, 32, Unsigned).into(),
        Element::I16 => IntegerType::get(ctx, 16, Signed).into(),
        Element::I32 => IntegerType::get(ctx, 32, Signed).into(),
        Element::I64 => IntegerType::get(ctx, 64, Signed).into(),
        Element::F16 => FP16Type::get(ctx).into(),
        Element::BF16 => BF16Type::get(ctx).into(),
        Element::C64 => crate::ir::portable::dialect::Complex64Type::get(ctx).into(),
        Element::C128 => crate::ir::portable::dialect::Complex128Type::get(ctx).into(),
        Element::F32 => FP32Type::get(ctx).into(),
        Element::F64 => FP64Type::get(ctx).into(),
    };
    ArrayType::get(ctx, element, spec.dims).into()
}

/// A single function under construction. Operand numbers reference arguments,
/// followed by results in insertion order. Pliron owns the SSA values.
pub struct Builder {
    pub(crate) function: Function,
    pub(crate) values: Vec<Value>,
}

impl Builder {
    pub fn new(inputs: Vec<TensorType>, outputs: Vec<TensorType>) -> Self {
        let mut ctx = Context::new();
        let inputs = inputs
            .into_iter()
            .map(|spec| tensor_type(&mut ctx, spec))
            .collect();
        let outputs = outputs
            .into_iter()
            .map(|spec| tensor_type(&mut ctx, spec))
            .collect();
        let signature = FunctionType::get(&ctx, inputs, outputs);
        let function = FuncOp::new(&mut ctx, ident!("main"), signature);
        let block = function.get_entry_block(&ctx);
        let values = block.deref(&ctx).arguments().collect();
        Self {
            function: Function {
                ctx,
                root: function.get_operation(),
            },
            values,
        }
    }

    fn resolve(&self, ids: &[usize]) -> Result<Vec<Value>> {
        ids.iter()
            .map(|&id| {
                self.values
                    .get(id)
                    .copied()
                    .ok_or_else(|| IrError(format!("undefined SSA value {id}")))
            })
            .collect()
    }

    pub fn push(
        &mut self,
        source: usize,
        op: Op,
        args: &[usize],
        result: TensorType,
    ) -> Result<usize> {
        Ok(self.append(source, op, args, [result])?.start)
    }

    /// Insert one operation atomically. An effect-only operation allocates no IDs.
    pub fn push_many(
        &mut self,
        source: usize,
        op: Op,
        args: &[usize],
        results: Vec<TensorType>,
    ) -> Result<Vec<usize>> {
        Ok(self.append(source, op, args, results)?.collect())
    }
    fn append(
        &mut self,
        source: usize,
        op: Op,
        args: &[usize],
        results: impl IntoIterator<Item = TensorType>,
    ) -> Result<std::ops::Range<usize>> {
        let operands = self.resolve(args)?;
        let block = self.function.entry();
        let ctx = &mut self.function.ctx;
        let types = results.into_iter().map(|t| tensor_type(ctx, t)).collect();
        let operation = op.build_many(ctx, source, operands, types)?;
        operation.insert_at_back(block, ctx);
        let start = self.values.len();
        self.values.extend(operation.deref(ctx).results());
        Ok(start..self.values.len())
    }

    /// Project an unfinished trace for transforms nested inside its callback.
    /// No terminator is inserted and subsequent pushes retain their value IDs.
    pub fn bind_prefix<P, S, E>(
        &self,
        inputs: &[S],
        error: impl Fn(IrError) -> E,
        resolve: impl Fn(&crate::ir::portable::Step, &[&S]) -> std::result::Result<(P, S), E>,
    ) -> std::result::Result<Vec<crate::ir::portable::BoundStep<P, S>>, E> {
        if inputs.len()
            != self
                .function
                .entry()
                .deref(&self.function.ctx)
                .get_num_arguments()
        {
            return Err(error(IrError("prefix binding arity mismatch".into())));
        }
        crate::ir::portable::plan::bind_steps(self.prefix().map_err(error)?, inputs, resolve)
    }

    pub fn prefix_plan(&self) -> Result<crate::ir::portable::ExecutionPlan> {
        let ctx = &self.function.ctx;
        crate::ir::portable::plan::plan_block(
            ctx,
            &self.function.entry().deref(ctx),
            &[],
            false,
            false,
        )
    }
    /// Per-result compatibility view. Effect-only operations are retained
    /// in prefix_plan, where they have an empty result list.
    pub fn prefix(&self) -> Result<Vec<crate::ir::portable::Step>> {
        self.prefix_plan()?.projections()
    }

    /// Finalize a primal whose residual results were discovered during traversal.
    pub fn finish_inferred(self, outputs: &[usize]) -> Result<Function> {
        use pliron::{builtin::attributes::TypeAttr, r#type::Typed};
        let ctx = &self.function.ctx;
        let args = self
            .function
            .entry()
            .deref(ctx)
            .arguments()
            .map(|v| v.get_type(ctx))
            .collect();
        let results = self
            .resolve(outputs)?
            .iter()
            .map(|v| v.get_type(ctx))
            .collect();
        let ty = FunctionType::get(ctx, args, results);
        let func = Operation::get_op::<FuncOp>(self.function.root, ctx).expect("function");
        func.set_attr_builtin_func_type(ctx, TypeAttr::new(ty.into()));
        self.finish(outputs)
    }

    pub fn finish(mut self, outputs: &[usize]) -> Result<Function> {
        let values = self.resolve(outputs)?;
        let block = self.function.entry();
        let ctx = &mut self.function.ctx;
        Operation::new(
            ctx,
            ReturnOp::get_concrete_op_info(),
            vec![],
            values,
            vec![],
            0,
        )
        .insert_at_back(block, ctx);
        self.function.verify()?;
        Ok(self.function)
    }
}

/// Task-local function. Structural checks precede domain-specific validation.
pub struct Function {
    pub(crate) ctx: Context,
    pub(crate) root: Ptr<Operation>,
}

impl Function {
    pub(crate) fn entry(&self) -> Ptr<pliron::basic_block::BasicBlock> {
        Operation::get_op::<FuncOp>(self.root, &self.ctx)
            .expect("function root")
            .get_entry_block(&self.ctx)
    }

    pub fn text(&self) -> String {
        self.root.deref(&self.ctx).disp(&self.ctx).to_string()
    }

    pub fn parse(text: &str) -> Result<Self> {
        use pliron::{irfmt::parsers::spaced, parsable::parse_from_str};
        let mut ctx = Context::new();
        let root = parse_from_str(spaced(Operation::top_level_parser()), &mut ctx, text)
            .map_err(|error| IrError(error.disp(&ctx).to_string()))?;
        let function = Self { ctx, root };
        function.verify()?;
        Ok(function)
    }

    fn verify(&self) -> Result<()> {
        verify_operation(self.root, &self.ctx)
            .map_err(|error| IrError(error.disp(&self.ctx).to_string()))?;
        let func = Operation::get_op::<FuncOp>(self.root, &self.ctx)
            .ok_or_else(|| IrError("expected function".into()))?;
        use pliron::{builtin::op_interfaces::OneRegionInterface, linked_list::ContainsLinkedList};
        if func
            .get_region(&self.ctx)
            .deref(&self.ctx)
            .iter(&self.ctx)
            .count()
            != 1
        {
            return Err(IrError("expected a single block".into()));
        }
        Ok(())
    }

    pub fn eliminate_duplicates(&mut self) -> Result<()> {
        self.optimize(&mut AnalysisManager::default())
    }

    fn optimize(&mut self, analyses: &mut AnalysisManager) -> Result<()> {
        let mut passes = Passes::default();
        passes.add_pass(EliminateDuplicates);
        passes
            .run(self.root, &mut self.ctx, analyses)
            .map_err(|error| IrError(error.disp(&self.ctx).to_string()))?;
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
            if !Op::can_merge(op, ctx) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use pliron::{linked_list::ContainsLinkedList, pass::Analysis};

    struct Size(usize);

    impl Analysis for Size {
        fn name(&self) -> &str {
            "operation count"
        }

        fn compute(
            root: Ptr<Operation>,
            ctx: &Context,
            _: &mut AnalysisManager,
        ) -> pliron::result::Result<Self> {
            let function = Operation::get_op::<FuncOp>(root, ctx).expect("function");
            Ok(Self(
                function.get_entry_block(ctx).deref(ctx).iter(ctx).count(),
            ))
        }
    }

    #[test]
    fn round_trip_and_invalidate() -> Result<()> {
        fn send<T: Send>() {}
        fn shared<T: Send + Sync>() {}
        send::<Context>();
        shared::<crate::ir::portable::ExecutionPlan>();
        for dims in [vec![], vec![2, 0, 3]] {
            let ty = TensorType {
                element: Element::F32,
                dims,
            };
            let mut builder = Builder::new(vec![ty.clone()], vec![ty.clone(); 3]);
            let a = builder.push(0, Op::Mul, &[0, 0], ty.clone())?;
            let b = builder.push(1, Op::Mul, &[0, 0], ty.clone())?;
            let sin = builder.push(2, Op::Sin, &[b], ty.clone())?;
            let sum = builder.push(3, Op::Add, &[a, sin], ty)?;
            let mut ir = builder.finish(&[sum, b, b])?;
            let mut analyses = AnalysisManager::default();
            assert_eq!(
                analyses
                    .get_analysis::<Size>(ir.root, &ir.ctx)
                    .expect("size analysis")
                    .0,
                5
            );
            ir.optimize(&mut analyses)?;
            assert!(analyses.try_get_analysis::<Size>(ir.root).is_none());
            assert_eq!(
                analyses
                    .get_analysis::<Size>(ir.root, &ir.ctx)
                    .expect("size analysis")
                    .0,
                4
            );
            let parsed = Function::parse(&ir.text())?;
            let ops: Vec<_> = parsed
                .entry()
                .deref(&parsed.ctx)
                .iter(&parsed.ctx)
                .collect();
            let product = ops[0].deref(&parsed.ctx).get_result(0);
            assert_eq!(product.num_uses(&parsed.ctx), 4);
            let plan = parsed.freeze()?;
            assert_eq!(plan.steps.len(), 3);
            assert_eq!(plan.returns[1], plan.returns[2]);
        }
        Ok(())
    }

    #[test]
    fn invalid_operands_do_not_consume_a_result_number() -> Result<()> {
        let ty = TensorType {
            element: Element::F64,
            dims: vec![2],
        };
        let mut builder = Builder::new(vec![ty.clone()], vec![ty.clone()]);
        assert!(builder.push(0, Op::Add, &[0], ty.clone()).is_err());
        assert!(builder.push(0, Op::Sin, &[1], ty.clone()).is_err());
        assert_eq!(builder.push(0, Op::Cos, &[0], ty)?, 1);
        assert_eq!(builder.finish(&[1])?.freeze()?.slot_count, 1);
        Ok(())
    }
}
