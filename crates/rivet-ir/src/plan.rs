use crate::{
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
use std::collections::HashMap;

/// Immutable slot assignment for one single-block function.
#[derive(Debug)]
pub struct ExecutionPlan {
    pub inputs: Vec<TensorType>,
    pub outputs: Vec<TensorType>,
    pub steps: Vec<Step>,
    pub slot_count: usize,
    pub returns: Vec<usize>,
}

#[derive(Debug)]
pub struct Step {
    pub op: Op,
    pub args: Vec<usize>,
    pub result: TensorType,
    pub source: usize,
    pub destination: Option<usize>,
    pub release: Vec<usize>,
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
    let dtype = if element.is::<FP32Type>() {
        Element::F32
    } else if element.is::<FP64Type>() {
        Element::F64
    } else {
        return Err(invalid("expected an F32 or F64 element type"));
    };
    Ok(TensorType {
        element: dtype,
        dims: tensor.dims.clone(),
    })
}

// Slot lifetimes are computed once, while Pliron still owns the use chains.
struct Binding {
    slot: usize,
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
        let inputs = block
            .arguments()
            .map(|v| spec(ctx, v.get_type(ctx)))
            .collect::<Result<Vec<_>>>()?;
        let result_types = signature.res_types();
        let outputs = result_types
            .iter()
            .map(|&ty| spec(ctx, ty))
            .collect::<Result<Vec<_>>>()?;
        let mut slot_count = inputs.len();
        let mut free = Vec::new();
        let mut bindings = HashMap::<Value, Binding>::new();
        for (slot, value) in block.arguments().enumerate() {
            let remaining = value.num_uses(ctx);
            if reuse && remaining == 0 {
                free.push(slot);
            }
            bindings.insert(value, Binding { slot, remaining });
        }
        let mut steps = Vec::new();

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
            let operation = Op::decode(ctx, ptr)?;
            let value = op.get_result(0);
            let result = spec(ctx, value.get_type(ctx))?;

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
                if reuse && binding.remaining == 0 {
                    release.push(binding.slot);
                }
            }
            // All operands are read before the result is assigned, so its
            // destination can reuse an operand whose final use is this step.
            free.extend(release.iter().copied());
            let remaining = value.num_uses(ctx);
            let destination = if reuse && remaining == 0 {
                None
            } else {
                let slot = if let Some(slot) = free.pop() {
                    slot
                } else {
                    slot_count += 1;
                    slot_count - 1
                };
                bindings.insert(value, Binding { slot, remaining });
                Some(slot)
            };
            steps.push(Step {
                op: operation,
                args,
                source,
                result,
                destination,
                release,
            });
        }
        Ok(ExecutionPlan {
            inputs,
            outputs,
            steps,
            slot_count,
            returns: returns.ok_or_else(|| invalid("missing return"))?,
        })
    }
}
