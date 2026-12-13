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
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExecutionPlan {
    pub inputs: Vec<TensorType>,
    pub outputs: Vec<TensorType>,
    pub steps: Vec<Step>,
    pub slot_count: usize,
    pub returns: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Step {
    pub op: Op,
    pub args: Vec<usize>,
    pub result: TensorType,
    pub source: usize,
    pub result_index: usize,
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
        block_plan(ctx, &block, &signature.res_types(), reuse)
    }
}

pub(crate) fn block_plan(
    ctx: &Context,
    block: &pliron::basic_block::BasicBlock,
    result_types: &[TypeHandle],
    reuse: bool,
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
        if Operation::get_op::<ReturnOp>(ptr, ctx).is_some()
            || Operation::get_op::<crate::dialect::YieldOp>(ptr, ctx).is_some()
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
        let results = crate::regions::projections(ctx, ptr, source)?;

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
        for (result_index, (source, operation, value)) in results.into_iter().enumerate() {
            let result = spec(ctx, value.get_type(ctx))?;
            let release = if result_index + 1 == op.get_num_results() {
                std::mem::take(&mut release)
            } else {
                vec![]
            };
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
                result_index,
                args: args.clone(),
                source,
                result,
                destination,
                release,
            });
        }
    }
    Ok(ExecutionPlan {
        inputs,
        outputs,
        steps,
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
    definition: Step,
}
impl<P, S> std::ops::Deref for BoundStep<P, S> {
    type Target = Step;
    fn deref(&self) -> &Step {
        &self.definition
    }
}
impl Step {
    fn bind<P, S>(self, op: P, spec: S) -> BoundStep<P, S> {
        BoundStep {
            definition: self,
            op,
            spec,
        }
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub struct FrozenBlock<P, S> {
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
        let inputs = self
            .inputs
            .iter()
            .map(&ty)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let outputs = self
            .outputs
            .iter()
            .map(|&id| {
                if id < self.inputs.len() {
                    ty(&self.inputs[id])
                } else {
                    ty(&self.steps[id - self.inputs.len()].spec)
                }
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let steps = self
            .steps
            .iter()
            .map(|step| {
                ty(&step.spec)?;
                let mut definition = step.definition.clone();
                if matches!(definition.op, Op::Bound) {
                    definition.op = resolve(&step.op)?;
                }
                Ok(definition)
            })
            .collect::<std::result::Result<Vec<_>, E>>()?;
        Ok(ExecutionPlan {
            slot_count: inputs.len() + steps.len(),
            inputs,
            outputs,
            steps,
            returns: self.outputs.clone(),
        })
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
        let steps = bind_steps(plan.steps, &inputs, resolve)?;
        Ok(FrozenBlock {
            inputs,
            steps,
            outputs: plan.returns,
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
    /// Only an unallocated definition plan can be restored as SSA.
    pub fn thaw(&self) -> Result<Function> {
        let mut builder = crate::Builder::new(self.inputs.clone(), self.outputs.clone());
        for step in &self.steps {
            let id = builder.push(
                step.source,
                step.op.clone(),
                &step.args,
                step.result.clone(),
            )?;
            if step.destination != Some(id) {
                return Err(invalid("expected definition order"));
            }
        }
        builder.finish(&self.returns)
    }
}
