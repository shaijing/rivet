//! Trace typed primitive calls into Pliron and replay verified single-block functions.
//! Context-bound handles never enter tensors or the frozen execution plan.

use std::collections::HashMap;

use pliron::{
    builtin::{attributes::TypeAttr, ops::FuncOp, types::FunctionType},
    context::{Context, Ptr},
    ident,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::{Operation, verify_operation},
    printable::Printable,
    r#type::{TypeHandle, Typed},
    value::Value,
};

use crate::ir::control::{Control, Instruction};
use crate::ir::dialect::{Capture, Return, Slot, tensor_type};
use crate::{
    DiffValue, Error, OpId, OpParams, Result, Tensor, TensorId, TensorSpec,
    TransformContext as Trace, TransformFrame, TransformKind,
};

mod captures;
pub(crate) mod control;
pub(crate) use crate::ir::dialect::options::pack;
pub(crate) use crate::ir::dialect::options::{unpack, write_fields};
mod lowering;
pub use crate::ir::hlo::LoweringCall;
pub(crate) use crate::ir::lowering::dtypes;
pub use crate::ir::lowering::{
    LoweringPlan, LoweringPolicy, LoweringRegistration, LoweringRule, LoweringStrategy,
};

mod dialect;
pub(crate) mod hlo;
pub(crate) use crate::ir::hlo::view_module;
pub use crate::ir::hlo::{LoweringContext, LoweringTarget};
pub(crate) mod rules;
pub(crate) use crate::ir::rules::{IrRegistration, IrRule, declare};

pub(crate) fn invalid(s: &str) -> Error {
    Error::Ir(s.into())
}

/// Static staging policy for a registered primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrKind {
    Direct,
    /// A deterministic factory has no traced operands. Its result is captured on use.
    Capture,
    /// Metadata-only execution stages the tensor operations it produces.
    Composite,
    Unsupported,
    Effectful,
}
impl IrKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Capture => "capture",
            Self::Composite => "composite",
            Self::Unsupported => "unsupported",
            Self::Effectful => "effectful",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Definition {
    pub(crate) name: &'static str,
    pub(crate) build: fn(&mut Context, Vec<TypeHandle>, Vec<Value>) -> Ptr<Operation>,
    pub(crate) replay: fn(&[&Tensor], &OpParams) -> Result<Vec<Tensor>>,
}

/// A task-local Pliron function. Freeze it to share across threads.
pub struct Program {
    ctx: Context,
    root: Ptr<Operation>,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    constants: Vec<Tensor>,
    // Concrete extents for a single value-specialized invocation.
    extents: HashMap<Ptr<Operation>, Vec<TensorSpec>>,
}

pub(crate) struct Builder {
    program: Program,
    pub(crate) region: bool,
    runtime: Option<Vec<Tensor>>,
    values: HashMap<usize, Value>,
    captures: HashMap<TensorId, Value>,
}

fn infer<'a>(
    id: OpId,
    specs: &[TensorSpec],
    params: &OpParams,
    capture: impl Fn(usize) -> Option<&'a Tensor>,
) -> Result<Option<Vec<TensorSpec>>> {
    let out = id
        .primitive()
        .abstract_eval(specs, &params.infer_options())?;
    let mut results = Vec::with_capacity(out.tensors.len());
    let mut measured = None;
    for mut v in out.tensors {
        if let Some(axis) = v.shape.iter_mut().find(|d| d.is_none()) {
            let Some(i) = captures::shape_operand(id) else {
                return Ok(None);
            };
            let Some(t) =
                capture(i).filter(|x| !x.is_tracer() && *x.device() == crate::Device::Cpu)
            else {
                return Ok(None);
            };
            let n = match measured {
                Some(n) => n,
                None => {
                    let n = captures::extent(id, specs, params, t)?;
                    measured = Some(n);
                    n
                }
            };
            *axis = Some(n);
        }
        let Some(s) = v.concrete() else {
            return Ok(None);
        };
        s.shape.checked_elem_count()?;
        results.push(s);
    }
    Ok(Some(results))
}

/// Trace a callback once over storage-free inputs. Returned leaves retain their order.
pub fn make_ir<O: DiffValue>(
    f: impl FnOnce(&[Tensor]) -> Result<O>,
    inputs: &[TensorSpec],
) -> Result<Program> {
    trace(TransformKind::Ir, f, inputs, None)
}

/// Stage one specialization under a JIT frame. The frozen plan is independent
/// of the tracing thread and can replay inside another transform.
pub fn trace_jit<O: DiffValue>(
    f: impl FnOnce(&[Tensor]) -> Result<O>,
    inputs: &[TensorSpec],
) -> Result<FrozenProgram> {
    trace(TransformKind::Jit, f, inputs, None)?.freeze()
}

/// A value-dependent primitive can share its executable with other inputs
/// yielding the same output signature. Static calls skip all device reads.
pub(crate) fn dynamic_outputs(
    id: OpId,
    xs: &[&Tensor],
    params: &OpParams,
) -> Result<Option<Vec<TensorSpec>>> {
    let Some(i) = captures::shape_operand(id) else {
        return Ok(None);
    };
    let specs = xs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
    if infer(id, &specs, params, |_| None)?.is_some() {
        return Ok(None);
    }
    let value = xs[i].cpu()?;
    infer(id, &specs, params, |j| (i == j).then_some(&value))
}

/// A single typed call already has all its operands and parameters. Build
/// the one-step plan directly, without a nested transform or tracer replay.
pub(crate) fn primitive_program(
    id: OpId,
    inputs: &[TensorSpec],
    params: OpParams,
    dynamic: Option<Vec<TensorSpec>>,
) -> Result<FrozenProgram> {
    primitive_with_operands(id, inputs, params, dynamic, 0)
}

// Eager coefficients are appended to the physical ABI. The original
// schema still infers the output from only the logical tensor operands.
pub(crate) fn primitive_with_operands(
    id: OpId,
    inputs: &[TensorSpec],
    params: OpParams,
    dynamic: Option<Vec<TensorSpec>>,
    lifted: usize,
) -> Result<FrozenProgram> {
    if inputs.is_empty() || id.primitive().ir.is_none() {
        return Err(invalid("expected a registered tensor primitive"));
    }
    let outputs = match dynamic {
        Some(outputs) => outputs,
        None => infer(id, &inputs[..inputs.len() - lifted], &params, |_| None)?
            .ok_or_else(|| invalid("data-dependent shape"))?,
    };
    let count = outputs.len();
    let n = inputs.len();
    let mut specs = inputs.to_vec();
    specs.extend(outputs);
    Ok(FrozenProgram {
        inputs: n,
        specs,
        constants: vec![],
        steps: vec![Instruction::Primitive(Step {
            op: id,
            inputs: (0..n).collect(),
            params,
            results: n..n + count,
            release: vec![],
        })],
        outputs: (n..n + count).collect(),
    })
}

/// Internal JIT entry. The boolean marks an invocation-specific plan which
/// must never be reused by input signature alone.
#[doc(hidden)]
pub fn trace_concrete_call<O: DiffValue>(
    f: impl FnOnce(&[Tensor]) -> Result<O>,
    inputs: &[Tensor],
) -> Result<(FrozenProgram, bool)> {
    let specs = inputs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
    let p = trace(TransformKind::Jit, f, &specs, Some(inputs))?;
    Ok((p.freeze()?, !p.extents.is_empty()))
}

fn trace<O: DiffValue>(
    kind: TransformKind,
    f: impl FnOnce(&[Tensor]) -> Result<O>,
    inputs: &[TensorSpec],
    runtime: Option<&[Tensor]>,
) -> Result<Program> {
    for x in inputs {
        if x.device.is_host() {
            return Err(Error::UnsupportedBackendOperation {
                op: "trace Host tensor",
            });
        }
        x.shape.checked_elem_count()?;
    }
    trace_region(kind, f, inputs, runtime, false)
}

fn trace_region<O: DiffValue>(
    kind: TransformKind,
    f: impl FnOnce(&[Tensor]) -> Result<O>,
    inputs: &[TensorSpec],
    runtime: Option<&[Tensor]>,
    region: bool,
) -> Result<Program> {
    let mut builder = Builder::new(inputs);
    builder.region = region;
    builder.runtime = runtime.map(<[_]>::to_vec);
    let ((frame, results), builder) = Trace::build_ir(kind, builder, |frame| {
        let args = inputs
            .iter()
            .cloned()
            .map(Tensor::abstract_tracer)
            .collect::<Result<Vec<_>>>()?;
        Trace::with_builder(frame, |b| {
            let ctx = &b.program.ctx;
            let block = b.program.entry();
            b.values.extend(
                args.iter()
                    .map(|x| x.ir_value_id().expect("fresh IR value"))
                    .zip(block.deref(ctx).arguments()),
            );
            Ok(())
        })?;
        Ok((frame, f(&args)?.tensors()))
    })?;
    builder.finish(frame, &results)
}

impl Builder {
    fn new(specs: &[TensorSpec]) -> Self {
        let mut ctx = Context::new();
        let ty = FunctionType::get(
            &ctx,
            specs.iter().map(|s| tensor_type(&ctx, s)).collect(),
            vec![],
        );
        let root = FuncOp::new(&mut ctx, ident!("main"), ty).get_operation();
        Self {
            program: Program {
                ctx,
                root,
                inputs: specs.to_vec(),
                outputs: vec![],
                constants: vec![],
                extents: HashMap::new(),
            },
            runtime: None,
            region: false,
            values: HashMap::new(),
            captures: HashMap::new(),
        }
    }

    fn resolve(&mut self, x: &Tensor, frame: TransformFrame) -> Result<Value> {
        if let Some(owner) = x.trace_frame()
            && !(self.region && owner != frame)
        {
            if owner != frame {
                return Err(invalid("cannot capture a tracer from another frame"));
            }
            return x
                .ir_value_id()
                .and_then(|i| self.values.get(&i))
                .copied()
                .ok_or_else(|| invalid("unbound IR input"));
        }
        if let Some(v) = self.captures.get(&x.id()) {
            return Ok(*v);
        }
        let block = self.program.entry();
        let ctx = &mut self.program.ctx;
        let ty = tensor_type(ctx, x.spec());
        let ptr = Operation::new(
            ctx,
            Capture::get_concrete_op_info(),
            vec![ty],
            vec![],
            vec![],
            0,
        );
        ptr.deref_mut(ctx)
            .attributes
            .set(ident!("slot"), Slot(self.program.constants.len()));
        self.program.constants.push(x.clone());
        ptr.insert_at_back(block, ctx);
        let v = ptr.deref(ctx).get_result(0);
        self.captures.insert(x.id(), v);
        Ok(v)
    }

    fn emit(
        frame: TransformFrame,
        id: OpId,
        xs: &[&Tensor],
        params: OpParams,
    ) -> Result<Vec<Tensor>> {
        let def = id
            .primitive()
            .ir
            .ok_or_else(|| invalid("missing dialect declaration"))?;
        let specs: Vec<_> = xs.iter().map(|x| x.spec().clone()).collect();
        let attrs = dialect::attributes(&params)?;
        let inferred = infer(id, &specs, &params, |i| xs.get(i).copied())?;
        let dynamic = inferred.is_none();
        let output_specs = if let Some(specs) = inferred {
            specs
        } else {
            // Only replay the subgraph needed to measure this extent.
            // Drop the builder borrow before executing tensor operations.
            let i = captures::shape_operand(id).ok_or_else(|| invalid("unknown dynamic shape"))?;
            let (prefix, inputs) = Trace::with_builder(frame, |b| {
                let inputs = b
                    .runtime
                    .clone()
                    .ok_or_else(|| Error::Ir(format!("{id}: data-dependent shape")))?;
                let arg = b.resolve(xs[i], frame)?;
                Ok((b.program.plan(Some(&[arg]), false)?, inputs))
            })?;
            Trace::with_parent(|| {
                let value = prefix.eval(&inputs)?[0].cpu()?;
                infer(id, &specs, &params, |j| (j == i).then_some(&value))?
                    .ok_or_else(|| invalid("unresolved dynamic shape"))
            })?
        };
        let results = output_specs
            .into_iter()
            .map(Tensor::abstract_tracer)
            .collect::<Result<Vec<_>>>()?;
        if id != OpId::Cast
            && let ([x], [y]) = (xs, results.as_slice())
        {
            y.inherit_weak(x);
        }
        Trace::with_builder(frame, |b| {
            let args = xs
                .iter()
                .map(|x| b.resolve(x, frame))
                .collect::<Result<_>>()?;
            let block = b.program.entry();
            let ctx = &mut b.program.ctx;
            let types = results.iter().map(|x| tensor_type(ctx, x.spec())).collect();
            let ptr = (def.build)(ctx, types, args);
            if dynamic {
                b.program
                    .extents
                    .insert(ptr, results.iter().map(|x| x.spec().clone()).collect());
            }
            ptr.deref_mut(ctx).attributes = attrs;
            ptr.insert_at_back(block, ctx);
            b.values.extend(
                results
                    .iter()
                    .map(|x| x.ir_value_id().expect("fresh IR value"))
                    .zip(ptr.deref(ctx).results()),
            );
            Ok(results)
        })
    }

    fn finish(mut self, frame: TransformFrame, results: &[Tensor]) -> Result<Program> {
        let values = results
            .iter()
            .map(|x| self.resolve(x, frame))
            .collect::<Result<Vec<_>>>()?;
        let block = self.program.entry();
        let p = &mut self.program;
        let ctx = &mut p.ctx;
        let args = block
            .deref(ctx)
            .arguments()
            .map(|v| v.get_type(ctx))
            .collect();
        let returns = values.iter().map(|v| v.get_type(ctx)).collect();
        let ty = FunctionType::get(ctx, args, returns);
        let func =
            Operation::get_op::<FuncOp>(p.root, ctx).ok_or_else(|| invalid("expected function"))?;
        func.set_attr_builtin_func_type(ctx, TypeAttr::new(ty.into()));
        Operation::new(
            ctx,
            Return::get_concrete_op_info(),
            vec![],
            values,
            vec![],
            0,
        )
        .insert_at_back(block, ctx);
        p.outputs = results.iter().map(|x| x.spec().clone()).collect();
        p.verify()?;
        Ok(self.program)
    }
}

#[derive(Clone)]
struct Step {
    op: OpId,
    inputs: Vec<usize>,
    params: OpParams,
    results: std::ops::Range<usize>,
    release: Vec<usize>,
}
/// A verified, context-independent plan with immutable captured tensors.
#[derive(Clone)]
pub struct FrozenProgram {
    inputs: usize,
    specs: Vec<TensorSpec>,
    constants: Vec<(usize, Tensor)>,
    steps: Vec<Instruction>,
    outputs: Vec<usize>,
}

impl Program {
    fn entry(&self) -> Ptr<pliron::basic_block::BasicBlock> {
        Operation::get_op::<FuncOp>(self.root, &self.ctx)
            .expect("constructed function")
            .get_entry_block(&self.ctx)
    }
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }
    /// Diagnostic Pliron text. Captures reference slots in this program.
    pub fn pliron_ir(&self) -> String {
        self.root.deref(&self.ctx).disp(&self.ctx).to_string()
    }
    /// Check Pliron structural invariants and re-infer operation result types.
    pub fn verify(&self) -> Result<()> {
        self.freeze().map(drop)
    }
    /// Replay through typed primitive binding, preserving enclosing transforms.
    pub fn eval(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.freeze()?.eval(inputs)
    }

    /// Validate SSA and reconstruct the executable from Pliron's use-def chains.
    pub fn freeze(&self) -> Result<FrozenProgram> {
        let ctx = &self.ctx;
        verify_operation(self.root, ctx).map_err(|e| Error::Ir(e.disp(ctx).to_string()))?;
        self.plan(None, false)
    }

    fn plan(&self, prefix: Option<&[Value]>, lift: bool) -> Result<FrozenProgram> {
        self.plan_block(self.entry(), &self.inputs, prefix, lift)
    }

    fn plan_block(
        &self,
        entry: Ptr<pliron::basic_block::BasicBlock>,
        inputs: &[TensorSpec],
        prefix: Option<&[Value]>,
        lift: bool,
    ) -> Result<FrozenProgram> {
        let ctx = &self.ctx;
        let block = entry.deref(ctx);
        let root = entry == self.entry();
        if !block
            .arguments()
            .map(|v| v.get_type(ctx))
            .eq(inputs.iter().map(|s| tensor_type(ctx, s)))
        {
            return Err(invalid("region block argument signature mismatch"));
        }
        let mut ids: HashMap<Value, usize> =
            block.arguments().enumerate().map(|(i, v)| (v, i)).collect();
        let mut plan = FrozenProgram {
            inputs: inputs.len(),
            specs: inputs.to_vec(),
            constants: vec![],
            steps: vec![],
            outputs: vec![],
        };
        if lift {
            plan.specs
                .extend(self.constants.iter().map(|t| t.spec().clone()));
            plan.inputs = plan.specs.len();
        }
        for ptr in block.iter(ctx) {
            let op = ptr.deref(ctx);
            let args = op
                .operands()
                .map(|v| {
                    ids.get(&v)
                        .copied()
                        .ok_or_else(|| invalid("undefined operand"))
                })
                .collect::<Result<Vec<_>>>()?;
            if Operation::get_op::<Return>(ptr, ctx).is_some() {
                if root && !args.iter().map(|&i| &plan.specs[i]).eq(&self.outputs) {
                    return Err(invalid("return signature mismatch"));
                }
                // Keep returned values alive even when returned repeatedly.
                let mut live = vec![false; plan.specs.len()];
                for &i in &args {
                    live[i] = true;
                }
                for step in plan.steps.iter_mut().rev() {
                    let (inputs, results, release) = step.parts_mut();
                    for i in results.chain(inputs.iter().copied()) {
                        if !std::mem::replace(&mut live[i], true) {
                            release.push(i);
                        }
                    }
                }
                plan.outputs = args;
                return Ok(plan);
            }
            let start = plan.specs.len();
            let results = if Operation::get_op::<Capture>(ptr, ctx).is_some() {
                if !root {
                    return Err(invalid("nested regions require explicit capture arguments"));
                }
                let slot = op
                    .attributes
                    .get::<Slot>(&ident!("slot"))
                    .ok_or_else(|| invalid("missing capture slot"))?;
                let x = self
                    .constants
                    .get(slot.0)
                    .ok_or_else(|| invalid("missing capture"))?;
                if lift {
                    ids.insert(op.get_result(0), self.inputs.len() + slot.0);
                    continue;
                }
                plan.constants.push((start, x.clone()));
                vec![x.spec().clone()]
            } else if op.num_regions() != 0 {
                let control = Control::decode(self, ptr, &args, &plan.specs)?;
                let results = control.verify(
                    &args
                        .iter()
                        .map(|&i| plan.specs[i].clone())
                        .collect::<Vec<_>>(),
                )?;
                plan.steps.push(Instruction::Region {
                    control: std::sync::Arc::new(control),
                    inputs: args,
                    results: start..start + results.len(),
                    release: vec![],
                });
                results
            } else {
                let name = Operation::get_opid(ptr, ctx);
                let id = name.name.to_string().parse::<OpId>()?;
                let def = id
                    .primitive()
                    .ir
                    .ok_or_else(|| invalid("unsupported IR operation"))?;
                if name.to_string() != def.name {
                    return Err(invalid("unexpected operation name"));
                }
                let params = dialect::decode(&op.attributes)?;
                let specs: Vec<_> = args.iter().map(|&i| plan.specs[i].clone()).collect();
                let results = infer(id, &specs, &params, |i| {
                    let slot = *args.get(i)?;
                    plan.constants
                        .iter()
                        .find(|(index, _)| *index == slot)
                        .map(|(_, x)| x)
                })?
                .or_else(|| self.extents.get(&ptr).cloned())
                .ok_or_else(|| invalid("missing dynamic extents"))?;
                plan.steps.push(Instruction::Primitive(Step {
                    op: id,
                    inputs: args,
                    params,
                    results: start..start + results.len(),
                    release: vec![],
                }));
                results
            };
            if !op
                .results()
                .map(|v| v.get_type(ctx))
                .eq(results.iter().map(|s| tensor_type(ctx, s)))
            {
                return Err(invalid("IR result type mismatch"));
            }
            ids.extend(op.results().enumerate().map(|(i, v)| (v, start + i)));
            plan.specs.extend(results);
        }
        if let Some(args) = prefix {
            plan.outputs = args
                .iter()
                .map(|v| {
                    ids.get(v)
                        .copied()
                        .ok_or_else(|| invalid("undefined shape operand"))
                })
                .collect::<Result<_>>()?;
            let mut needed = vec![false; plan.specs.len()];
            for &i in &plan.outputs {
                needed[i] = true;
            }
            for step in plan.steps.iter().rev() {
                if step.results().any(|i| needed[i]) {
                    for &i in step.inputs() {
                        needed[i] = true;
                    }
                }
            }
            plan.steps.retain(|step| step.results().any(|i| needed[i]));
            return Ok(plan);
        }
        Err(invalid("missing return"))
    }
}

impl FrozenProgram {
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.specs[..self.inputs]
    }
    pub fn outputs(&self) -> impl Iterator<Item = &TensorSpec> {
        self.outputs.iter().map(|&i| &self.specs[i])
    }
    /// Replay through typed primitive binding, preserving enclosing transforms.
    pub fn eval(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        if !inputs.iter().map(Tensor::spec).eq(self.inputs()) {
            return Err(invalid("input shape, dtype or device mismatch"));
        }
        for x in inputs {
            x.check_operand(Trace::current())?;
        }
        let mut env = vec![None; self.specs.len()];
        for (v, x) in env.iter_mut().zip(inputs) {
            *v = Some(x.clone())
        }
        for (i, x) in &self.constants {
            env[*i] = Some(x.clone());
        }
        fn read(t: &Option<Tensor>) -> Result<&Tensor> {
            t.as_ref().ok_or_else(|| invalid("unbound value"))
        }
        for step in &self.steps {
            let args = step
                .inputs()
                .iter()
                .map(|&i| read(&env[i]))
                .collect::<Result<Vec<_>>>()?;
            let result = match step {
                Instruction::Primitive(step) => {
                    let def = step
                        .op
                        .primitive()
                        .ir
                        .ok_or_else(|| invalid("missing replay rule"))?;
                    (def.replay)(&args, &step.params)?
                }
                Instruction::Region { control, .. } => {
                    control.bind(&args.into_iter().cloned().collect::<Vec<_>>())?
                }
            };
            if !result
                .iter()
                .map(Tensor::spec)
                .eq(&self.specs[step.results()])
            {
                return Err(invalid("replay result mismatch"));
            }
            for (i, t) in step.results().zip(result) {
                env[i] = Some(t);
            }
            for &i in step.release() {
                env[i] = None;
            }
        }
        self.outputs
            .iter()
            .map(|&i| read(&env[i]).cloned())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use pliron::{irfmt::parsers::spaced, parsable::parse_from_str};

    use crate::ir::*;
    use crate::{DType, Device, PRIMITIVES};

    #[test]
    fn directly_staged_names_identify_the_registered_primitive() {
        for p in &PRIMITIVES {
            assert_eq!(p.ir.is_some(), p.ir_kind == IrKind::Direct);
            if let Some(def) = p.ir {
                assert_eq!(def.name, format!("rivet.{}", p.name));
            }
        }
    }

    #[test]
    fn tensor_dialect_roundtrips_in_a_fresh_context() -> Result<()> {
        let spec = TensorSpec::new((2, 3), DType::F32, Device::Cpu);
        let p = make_ir(
            |xs| {
                xs[0]
                    .reshape_infer(&[-1, 2])?
                    .roll(-1, 1)?
                    .clamp(-1.0f32, 1.0)?
                    .affine(-2., 0.25)?
                    .sum_dims(&[-1], true)
            },
            &[spec],
        )?;
        let text = p.pliron_ir();
        let mut ctx = Context::new();
        let root = parse_from_str(spaced(Operation::top_level_parser()), &mut ctx, &text)
            .map_err(|e| Error::Ir(e.disp(&ctx).to_string()))?;
        let parsed = Program { ctx, root, ..p };
        parsed.verify()?;
        let x = Tensor::ones((2, 3), DType::F32, &Device::Cpu)?;
        assert_eq!(parsed.eval(&[x])?[0].to_vec::<f32>()?, [-3.5; 3]);
        Ok(())
    }

    #[test]
    fn nested_control_roundtrips_without_operation_handles() -> Result<()> {
        let p = make_ir(
            |xs| {
                crate::while_loop(
                    |v| v.lt(&xs[1]),
                    |v| crate::cond(&v.lt(&xs[2])?, || v.add(&xs[3]), || v.add(&xs[4])),
                    &xs[0],
                    Some(6),
                )
            },
            &vec![TensorSpec::new((), DType::I64, Device::Cpu); 5],
        )?;
        let text = p.pliron_ir();
        let mut ctx = Context::new();
        let root = parse_from_str(spaced(Operation::top_level_parser()), &mut ctx, &text)
            .map_err(|e| Error::Ir(e.disp(&ctx).to_string()))?;
        let parsed = Program { ctx, root, ..p };
        let plan = parsed.freeze()?;
        assert_eq!(plan.regions()[1].program.regions().len(), 2);
        let args = [0i64, 6, 3, 1, 4].map(|v| Tensor::from_slice(&[v], (), &Device::Cpu).unwrap());
        assert_eq!(plan.eval(&args)?[0].to_scalar::<i64>()?, 7);
        Ok(())
    }
}
