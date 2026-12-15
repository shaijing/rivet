use crate::ir::portable::{
    Element, Function, IrError, Op, Result, TensorType,
    dialect::{ArrayType, ReturnOp, SourceIndex},
};
use pliron::{
    builtin::{
        ops::FuncOp,
        type_interfaces::FunctionTypeInterface,
        types::{FP32Type, FP64Type, FunctionType},
    },
    context::Context,
    ident,
    linked_list::ContainsLinkedList,
    operation::Operation,
    r#type::{TypeHandle, Typed},
    value::Value,
};
use smallvec::SmallVec;
use std::collections::HashMap;

/// SSA identity never depends on storage slot reuse.
pub type ValueId = usize;
pub type OpId = usize;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Producer {
    Argument(usize),
    Operation { operation: OpId, result: usize },
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueInfo {
    pub ty: crate::ir::portable::ValueType,
    pub producer: Producer,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FrozenOp {
    pub op: Op,
    pub operands: SmallVec<[ValueId; 4]>,
    pub results: SmallVec<[ValueId; 2]>,
    pub source: usize,
    pub release: Vec<usize>,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExecutionPlan {
    pub inputs: Vec<TensorType>,
    pub outputs: Vec<TensorType>,
    pub steps: Vec<FrozenOp>,
    pub values: Vec<ValueInfo>,
    /// Indexed by ValueId. Unused results need no physical storage.
    pub slots: Vec<Option<usize>>,
    pub slot_count: usize,
    pub returns: Vec<ValueId>,
}

/// Single-value view for transforms that walk definitions individually.
#[derive(Debug, Clone)]
pub struct Step {
    pub op: Op,
    pub args: Vec<ValueId>,
    pub result: TensorType,
    pub source: usize,
    pub result_index: usize,
}
impl ValueInfo {
    pub fn tensor_type(&self) -> Result<TensorType> {
        self.ty.as_tensor()?.specialize(&Default::default())
    }
}
impl ExecutionPlan {
    pub fn slot(&self, id: ValueId) -> Result<usize> {
        self.slots
            .get(id)
            .copied()
            .flatten()
            .ok_or_else(|| invalid("value has no live storage"))
    }
    pub fn result_types(&self, step: &FrozenOp) -> Result<Vec<TensorType>> {
        step.results
            .iter()
            .map(|&id| {
                self.values
                    .get(id)
                    .ok_or_else(|| invalid("unknown result"))?
                    .tensor_type()
            })
            .collect()
    }
    pub(crate) fn projections(&self) -> Result<Vec<Step>> {
        self.steps
            .iter()
            .flat_map(|step| {
                step.results
                    .iter()
                    .enumerate()
                    .map(move |(result_index, &id)| {
                        Ok(Step {
                            op: step.op.project(result_index),
                            args: step.operands.to_vec(),
                            result: self.values[id].tensor_type()?,
                            source: step.source,
                            result_index,
                        })
                    })
            })
            .collect()
    }
}
fn invalid(message: &str) -> IrError {
    IrError(message.into())
}

pub(crate) fn spec(ctx: &Context, handle: TypeHandle) -> Result<TensorType> {
    let ty = handle.deref(ctx);
    let tensor = ty
        .downcast_ref::<ArrayType>()
        .ok_or_else(|| invalid("expected rivet.tensor"))?;
    let element = tensor.element.deref(ctx);
    use pliron::builtin::types::{BF16Type, FP16Type, IntegerType, Signedness::*};
    let dtype = if let Some(i) = element.downcast_ref::<IntegerType>() {
        match (i.width(), i.signedness()) {
            (1, Signless) => Element::Bool,
            (8, Unsigned) => Element::U8,
            (32, Unsigned) => Element::U32,
            (16, Signed) => Element::I16,
            (32, Signed) => Element::I32,
            (64, Signed) => Element::I64,
            _ => return Err(invalid("unsupported integer type")),
        }
    } else if element.is::<FP16Type>() {
        Element::F16
    } else if element.is::<BF16Type>() {
        Element::BF16
    } else if element.is::<crate::ir::portable::dialect::Complex64Type>() {
        Element::C64
    } else if element.is::<crate::ir::portable::dialect::Complex128Type>() {
        Element::C128
    } else if element.is::<FP32Type>() {
        Element::F32
    } else if element.is::<FP64Type>() {
        Element::F64
    } else {
        return Err(invalid("unsupported tensor element type"));
    };
    Ok(TensorType {
        element: dtype,
        dims: tensor.dims.clone(),
    })
}

// Slot lifetimes are computed once, while Pliron still owns the use chains.
struct Binding {
    id: ValueId,
    remaining: usize,
}

impl Function {
    pub fn freeze(&self) -> Result<ExecutionPlan> {
        self.plan(true)
    }

    /// Read-only traversal with stable definition numbers for transformation passes.
    /// Each operation receives its own index, including unused effectful operations.
    pub fn definitions(&self) -> Result<ExecutionPlan> {
        self.plan(false)
    }

    fn plan(&self, reuse: bool) -> Result<ExecutionPlan> {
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
        block_plan(ctx, &block, &signature.res_types(), reuse)
    }
}

pub(crate) fn block_plan(
    ctx: &Context,
    block: &pliron::basic_block::BasicBlock,
    result_types: &[TypeHandle],
    reuse: bool,
) -> Result<ExecutionPlan> {
    plan_block(ctx, block, result_types, reuse, true)
}

pub(crate) fn plan_block(
    ctx: &Context,
    block: &pliron::basic_block::BasicBlock,
    result_types: &[TypeHandle],
    reuse: bool,
    terminated: bool,
) -> Result<ExecutionPlan> {
    let inputs = block
        .arguments()
        .map(|v| spec(ctx, v.get_type(ctx)))
        .collect::<Result<Vec<_>>>()?;
    let outputs = result_types
        .iter()
        .map(|&ty| spec(ctx, ty))
        .collect::<Result<Vec<_>>>()?;
    let mut slot_count = inputs.len();
    let mut values = inputs
        .iter()
        .enumerate()
        .map(|(i, t)| ValueInfo {
            ty: t.value_type(),
            producer: Producer::Argument(i),
        })
        .collect::<Vec<_>>();
    let mut slots = (0..inputs.len()).map(Some).collect::<Vec<_>>();
    let mut free = Vec::new();
    let mut bindings = HashMap::<Value, Binding>::new();
    for (slot, value) in block.arguments().enumerate() {
        let remaining = value.num_uses(ctx);
        if reuse && remaining == 0 {
            free.push(slot);
        }
        bindings.insert(
            value,
            Binding {
                id: slot,
                remaining,
            },
        );
    }
    let mut steps = Vec::new();

    let mut returns = (!terminated).then(Vec::new);
    for ptr in block.iter(ctx) {
        let op = ptr.deref(ctx);
        if Operation::get_op::<ReturnOp>(ptr, ctx).is_some()
            || Operation::get_op::<crate::ir::portable::dialect::YieldOp>(ptr, ctx).is_some()
        {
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
                            .map(|binding| binding.id)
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
        let operation = Op::decode(ctx, ptr)?;
        if !operation
            .kind()?
            .schema()
            .accepts(op.get_num_operands(), op.get_num_results())
        {
            return Err(invalid("operation signature differs from catalogue"));
        }

        let mut args: SmallVec<[ValueId; 4]> = SmallVec::with_capacity(op.get_num_operands());
        let mut release = Vec::new();
        for operand in op.operands() {
            let binding = bindings
                .get_mut(&operand)
                .ok_or_else(|| invalid("operand outside the verified block"))?;
            args.push(binding.id);
            binding.remaining = binding
                .remaining
                .checked_sub(1)
                .ok_or_else(|| invalid("inconsistent Pliron use count"))?;
            if reuse && binding.remaining == 0 {
                release.push(slots[binding.id].ok_or_else(|| invalid("dead operand"))?);
            }
        }
        // All inputs are read before any of the destinations are written.
        free.extend(release.iter().copied());
        let mut results = SmallVec::with_capacity(op.get_num_results());
        for (result, value) in op.results().enumerate() {
            let id = values.len();
            let mut ty = spec(ctx, value.get_type(ctx))?.value_type();
            let weak = match &operation {
                Op::Scalar(_) => true,
                Op::Region(crate::ir::portable::RegionKind::Call, bodies) => {
                    let body = &bodies[0];
                    body.values[body.returns[result]].ty.as_tensor()?.weak_type
                }
                Op::Region(..)
                | Op::Cast
                | Op::Bound
                | Op::Less
                | Op::Eq
                | Op::Ne
                | Op::Le
                | Op::Ge
                | Op::LoopIndex
                | Op::LoopGuard => false,
                _ => {
                    !args.is_empty()
                        && args
                            .iter()
                            .all(|&i| values[i].ty.as_tensor().is_ok_and(|s| s.weak_type))
                }
            };
            if let crate::ir::portable::ValueType::Tensor(t) = &mut ty {
                t.weak_type = weak
            }
            values.push(ValueInfo {
                ty,
                producer: Producer::Operation {
                    operation: steps.len(),
                    result,
                },
            });
            let remaining = value.num_uses(ctx);
            let slot = if reuse && remaining == 0 {
                None
            } else {
                Some(free.pop().unwrap_or_else(|| {
                    slot_count += 1;
                    slot_count - 1
                }))
            };
            slots.push(slot);
            results.push(id);
            bindings.insert(value, Binding { id, remaining });
        }
        steps.push(FrozenOp {
            op: operation,
            operands: args,
            source,
            results,
            release,
        });
    }
    Ok(ExecutionPlan {
        inputs,
        outputs,
        steps,
        values,
        slots,
        slot_count,
        returns: returns.ok_or_else(|| invalid("missing return"))?,
    })
}

/// Immutable semantic binding of a Pliron definition. All operand references
/// and source locations remain those of the verified definition plan.
#[derive(Debug, Clone)]
pub struct BoundStep<P, S> {
    pub op: P,
    pub spec: S,
    pub args: Vec<ValueId>,
    pub result_index: usize,
    pub source: usize,
}
impl Step {
    fn bind<P, S>(self, op: P, spec: S) -> BoundStep<P, S> {
        BoundStep {
            op,
            spec,
            args: self.args,
            result_index: self.result_index,
            source: self.source,
        }
    }
}
#[derive(Debug)]
#[non_exhaustive]
pub struct FrozenBlock<P, S> {
    pub plan: ExecutionPlan,
    pub inputs: Vec<S>,
    pub steps: Vec<BoundStep<P, S>>,
    pub outputs: Vec<usize>,
    pub uses: Vec<usize>,
}
impl<P, S> FrozenBlock<P, S> {
    /// Resolve only runtime-bound payloads, retaining the Pliron definition
    /// numbers, attributes, result types and original source locations.
    pub fn export<E>(
        &self,
        ty: impl Fn(&S) -> std::result::Result<TensorType, E>,
        resolve: impl Fn(&P) -> std::result::Result<Op, E>,
    ) -> std::result::Result<ExecutionPlan, E> {
        let mut plan = self.plan.clone();
        for input in &self.inputs {
            ty(input)?;
        }
        for step in &self.steps {
            ty(&step.spec)?;
        }
        for op in &mut plan.steps {
            if matches!(op.op, Op::Bound) {
                op.op = resolve(&self.steps[op.results[0] - self.inputs.len()].op)?;
            }
        }
        Ok(plan)
    }
}
impl Function {
    /// Bind device-specific values without recomputing SSA liveness in clients.
    pub fn bind<P, S, E>(
        &self,
        inputs: Vec<S>,
        error: impl Fn(IrError) -> E,
        resolve: impl Fn(&Step, &[&S]) -> std::result::Result<(P, S), E>,
    ) -> std::result::Result<FrozenBlock<P, S>, E> {
        let plan = self.definitions().map_err(&error)?;
        if plan.inputs.len() != inputs.len() {
            return Err(error(invalid("binding arity mismatch")));
        }
        let block = self.entry().deref(&self.ctx);
        let uses = block
            .arguments()
            .chain(
                block
                    .iter(&self.ctx)
                    .flat_map(|op| op.deref(&self.ctx).results().collect::<Vec<_>>()),
            )
            .map(|v| v.num_uses(&self.ctx))
            .collect();
        let steps = bind_steps(plan.projections().map_err(&error)?, &inputs, resolve)?;
        Ok(FrozenBlock {
            inputs,
            steps,
            outputs: plan.returns.clone(),
            plan,
            uses,
        })
    }
}
pub(crate) fn bind_steps<P, S, E>(
    steps: Vec<Step>,
    inputs: &[S],
    resolve: impl Fn(&Step, &[&S]) -> std::result::Result<(P, S), E>,
) -> std::result::Result<Vec<BoundStep<P, S>>, E> {
    let mut result: Vec<BoundStep<P, S>> = Vec::with_capacity(steps.len());
    for step in steps {
        let args = step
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
        let (op, spec) = resolve(&step, &args)?;
        result.push(step.bind(op, spec));
    }
    Ok(result)
}
impl ExecutionPlan {
    /// Validate all immutable references before rebuilding Pliron SSA.
    pub fn validate(&self) -> Result<()> {
        let mut next = self.inputs.len();
        for (i, t) in self.inputs.iter().enumerate() {
            if self.values.get(i)
                != Some(&ValueInfo {
                    ty: t.value_type(),
                    producer: Producer::Argument(i),
                })
            {
                return Err(invalid("invalid argument definition"));
            }
        }
        for (operation, s) in self.steps.iter().enumerate() {
            if s.operands.iter().any(|&i| i >= next) {
                return Err(invalid("undefined operand"));
            }
            for (result, &id) in s.results.iter().enumerate() {
                if id != next
                    || self.values.get(id).map(|v| v.producer)
                        != Some(Producer::Operation { operation, result })
                {
                    return Err(invalid("invalid result producer"));
                }
                next += 1;
            }
        }
        if self.values.len() != next
            || self.returns.len() != self.outputs.len()
            || self.returns.iter().zip(&self.outputs).any(|(&i, t)| {
                self.values
                    .get(i)
                    .and_then(|v| v.tensor_type().ok())
                    .as_ref()
                    != Some(t)
            })
        {
            return Err(invalid("invalid return definitions"));
        }
        Ok(())
    }
    pub fn thaw(&self) -> Result<Function> {
        self.validate()?;
        let mut builder =
            crate::ir::portable::Builder::new(self.inputs.clone(), self.outputs.clone());
        for step in &self.steps {
            builder.push_many(
                step.source,
                step.op.clone(),
                &step.operands,
                self.result_types(step)?,
            )?;
        }
        builder.finish(&self.returns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::portable::{Builder, RegionKind};
    #[test]
    fn effect_and_variadic_results_survive_slot_reuse_and_text_roundtrip() -> Result<()> {
        let t = TensorType {
            element: Element::F64,
            dims: vec![],
        };
        let mut body = Builder::new(vec![t.clone()], vec![t.clone(); 3]);
        let neg = body.push(0, Op::Neg, &[0], t.clone())?;
        let triple = body.finish(&[0, neg, 0])?.definitions()?;
        let empty = Builder::new(vec![t.clone()], vec![])
            .finish(&[])?
            .definitions()?;
        let mut b = Builder::new(vec![t.clone()], vec![t.clone(); 3]);
        let call = |p| Op::Region(RegionKind::Call, vec![p]);
        assert!(b.push_many(9, Op::Sin, &[0], vec![]).is_err());
        assert!(
            b.push_many(9, call(triple.clone()), &[0], vec![t.clone()])
                .is_err()
        );
        assert!(b.push_many(10, call(empty), &[0], vec![])?.is_empty());
        let ids = b.push_many(20, call(triple), &[0], vec![t.clone(); 3])?;
        assert_eq!(ids, [1, 2, 3]);
        assert_eq!(b.prefix_plan()?.steps.len(), 2);
        let sum = b.push(30, Op::Add, &[1, 3], t)?;
        let f = b.finish(&[sum, 3, sum])?;
        let def = f.definitions()?;
        let plan = f.freeze()?;
        assert_eq!(def.values, plan.values);
        assert_eq!(plan.returns, [4, 3, 4]);
        assert_eq!(plan.steps.len(), 3);
        assert_eq!(
            plan.steps.iter().map(|s| s.source).collect::<Vec<_>>(),
            [10, 20, 30]
        );
        assert_eq!(
            plan.values[3].producer,
            Producer::Operation {
                operation: 1,
                result: 2
            }
        );
        assert!(plan.steps[0].results.is_empty());
        assert_eq!(plan.steps[1].results.as_slice(), ids);
        assert_eq!(plan.slots[2], None);
        assert_eq!(plan.slot_count, 2);
        assert_eq!(plan.slot(0)?, plan.slot(1)?);
        assert_ne!(plan.slot(4)?, plan.slot(3)?);
        let parsed = Function::parse(&f.text())?;
        assert_eq!(parsed.definitions()?, def);
        assert_eq!(plan.thaw()?.definitions()?, def);
        let mut bad = def.clone();
        bad.values[1].producer = Producer::Argument(1);
        assert!(bad.thaw().is_err());
        let mut bad = def;
        bad.steps[0].operands[0] = 1;
        assert!(bad.thaw().is_err());
        Ok(())
    }
}
