//! Closed, typed subprograms. Region arguments consist of carry leaves
//! followed by the live lexical captures, in first-use order.

use std::{
    ops::Range,
    sync::{Arc, LazyLock},
};

use crate::ir::*;
use crate::{DType, Device, backend::xla};

#[derive(Clone)]
pub(super) enum Instruction {
    Primitive(Step),
    Region {
        control: Arc<Control>,
        inputs: Vec<usize>,
        results: Range<usize>,
        release: Vec<usize>,
    },
}
impl Instruction {
    pub(super) fn inputs(&self) -> &[usize] {
        match self {
            Self::Primitive(s) => &s.inputs,
            Self::Region { inputs, .. } => inputs,
        }
    }
    pub(super) fn release(&self) -> &[usize] {
        match self {
            Self::Primitive(s) => &s.release,
            Self::Region { release, .. } => release,
        }
    }
    pub(super) fn results(&self) -> Range<usize> {
        match self {
            Self::Primitive(s) => s.results.clone(),
            Self::Region { results, .. } => results.clone(),
        }
    }
    pub(super) fn parts_mut(&mut self) -> (&mut Vec<usize>, Range<usize>, &mut Vec<usize>) {
        match self {
            Self::Primitive(s) => (&mut s.inputs, s.results.clone(), &mut s.release),
            Self::Region {
                inputs,
                results,
                release,
                ..
            } => (inputs, results.clone(), release),
        }
    }
}

/// Logical input and output types of a closed control-flow region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionSignature {
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
}
#[derive(Clone)]
pub(crate) struct Region {
    pub program: Arc<FrozenProgram>,
    pub signature: RegionSignature,
    pub arity: usize,
}

pub(crate) struct TracedRegion {
    pub region: Region,
    pub values: Vec<Tensor>,
}
pub(crate) fn verify_carry(expected: &[TensorSpec], actual: &[TensorSpec]) -> Result<()> {
    if actual.len() != expected.len() {
        return Err(invalid("loop carry leaf count changed"));
    }
    for (i, (before, after)) in expected.iter().zip(actual).enumerate() {
        if before != after {
            return Err(Error::Ir(format!(
                "loop carry leaf {i} must retain shape, dtype and device. Expected {before:?}, got {after:?}"
            )));
        }
    }
    Ok(())
}

impl Region {
    pub(crate) fn verify_device(&self, device: Device) -> Result<()> {
        if device.is_host()
            || self
                .signature
                .inputs
                .iter()
                .chain(&self.signature.outputs)
                .any(|s| s.device != device)
        {
            return Err(invalid(
                "region arguments, captures and results must share one XLA device",
            ));
        }
        Ok(())
    }

    pub fn trace(
        specs: &[TensorSpec],
        f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    ) -> Result<TracedRegion> {
        let p = trace_region(TransformKind::Ir, f, specs, None, true)?;
        verify_operation(p.root, &p.ctx).map_err(|e| Error::Ir(e.disp(&p.ctx).to_string()))?;
        let plan = p.plan(None, true)?;
        let signature = RegionSignature {
            inputs: plan.inputs().to_vec(),
            outputs: p.outputs,
        };
        Ok(TracedRegion {
            region: Self {
                arity: specs.len(),
                program: Arc::new(plan),
                signature,
            },
            values: p.constants,
        })
    }
    pub fn eval(&self, args: &[Tensor], captures: &[Tensor]) -> Result<Vec<Tensor>> {
        self.program.eval(&[args, captures].concat())
    }
    pub fn captures(&self) -> usize {
        self.signature.inputs.len() - self.arity
    }
}

/// Higher-order primitives with two closed regions and a variadic signature.
/// Scan length counts body invocations after optional unrolling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionPrimitive {
    Cond,
    While { max_steps: Option<usize> },
    Scan { length: usize },
}

#[derive(Clone)]
pub(crate) struct Control {
    pub kind: RegionPrimitive,
    pub a: Region,
    pub b: Region,
    pub checkpoint: bool,
}
impl Control {
    pub fn carry(&self) -> usize {
        if matches!(self.kind, RegionPrimitive::Cond) {
            1
        } else {
            self.a.arity
        }
    }
    pub fn split<'a, T>(&self, xs: &'a [T]) -> (&'a [T], &'a [T], &'a [T]) {
        let (carry, rest) = xs.split_at(self.carry());
        let (a, b) = rest.split_at(self.a.captures());
        (carry, a, b)
    }
    pub fn verify(&self, specs: &[TensorSpec]) -> Result<Vec<TensorSpec>> {
        let n = self.carry();
        if n == 0
            || specs.len() != n + self.a.captures() + self.b.captures()
            || specs
                .iter()
                .any(|s| s.device != specs[0].device || s.device.is_host())
        {
            return Err(invalid(
                "control flow requires nonempty operands on one XLA device",
            ));
        }
        let (carry, a, b) = self.split(specs);
        let pred = TensorSpec::new((), DType::U8, specs[0].device);
        for (r, cap) in [(&self.a, a), (&self.b, b)] {
            r.verify_device(specs[0].device)?;
            let explicit = if matches!(self.kind, RegionPrimitive::Cond) {
                &[][..]
            } else {
                carry
            };
            if !explicit.iter().chain(cap).eq(&r.signature.inputs) {
                return Err(invalid("region input signature mismatch"));
            }
        }
        let out = &self.b.signature.outputs;
        match self.kind {
            RegionPrimitive::Cond => {
                if carry != [pred] || out.is_empty() || *out != self.a.signature.outputs {
                    return Err(Error::Ir(format!(
                        "cond requires a scalar u8 predicate and matching branch outputs. got {carry:?}, {:?} vs {out:?}",
                        self.a.signature.outputs
                    )));
                }
            }
            _ => {
                if self.a.signature.outputs != [pred] {
                    return Err(invalid("while predicate must be a scalar u8 tensor"));
                }
                verify_carry(carry, out)?;
            }
        }
        Ok(out.clone())
    }
    pub fn bind(self: &Arc<Self>, xs: &[Tensor]) -> Result<Vec<Tensor>> {
        let specs = xs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
        let outputs = self.verify(&specs)?;
        let Some(frame) = Trace::current() else {
            return self.eager(xs, &specs, outputs);
        };
        for x in xs {
            x.check_operand(Some(frame))?;
        }
        if Trace::has_builder() {
            let ys = outputs
                .into_iter()
                .map(Tensor::abstract_tracer)
                .collect::<Result<Vec<_>>>()?;
            Trace::with_builder(frame, |builder| {
                let args = xs
                    .iter()
                    .map(|x| builder.resolve(x, frame))
                    .collect::<Result<_>>()?;
                let block = builder.program.entry();
                let ctx = &mut builder.program.ctx;
                let types = ys.iter().map(|y| tensor_type(ctx, y.spec())).collect();
                let ptr = self.emit(ctx, types, args)?;
                ptr.insert_at_back(block, ctx);
                builder.values.extend(
                    ys.iter()
                        .map(|y| y.ir_value_id().unwrap())
                        .zip(ptr.deref(ctx).results()),
                );
                Ok(())
            })?;
            return Ok(ys);
        }
        if !xs.iter().any(|x| x.trace_frame() == Some(frame)) {
            return Trace::with_parent(|| self.bind(xs));
        }
        match frame.kind {
            TransformKind::Vmap => crate::tensor::control::batch(self, xs),
            TransformKind::Jet | TransformKind::Jvp | TransformKind::Vjp => {
                crate::tensor::ad::control::apply(self, xs, frame)
            }
            _ => Err(invalid("control flow requires a tracing builder")),
        }
    }
    fn eager(
        self: &Arc<Self>,
        xs: &[Tensor],
        inputs: &[TensorSpec],
        out: Vec<TensorSpec>,
    ) -> Result<Vec<Tensor>> {
        static PROGRAMS: LazyLock<xla::cache::Cache<(Device, String), rivet_pjrt::PjrtExecutable>> =
            LazyLock::new(xla::cache::Cache::new);
        let n = inputs.len();
        let results = n..n + out.len();
        let plan = FrozenProgram {
            inputs: n,
            specs: [inputs, &out].concat(),
            constants: vec![],
            steps: vec![Instruction::Region {
                control: self.clone(),
                inputs: (0..n).collect(),
                results: results.clone(),
                release: vec![],
            }],
            outputs: results.collect(),
        };
        let device = inputs[0].device;
        let key = (
            device,
            plan.stablehlo_ir_with(LoweringContext::for_location(device)?)?,
        );
        let program = PROGRAMS.get(&key, || -> Result<_> {
            xla::client(device)?
                .compile_generated(
                    &key.1,
                    out.iter()
                        .map(|s| s.shape.elem_count() * s.dtype.size_in_bytes()),
                )
                .map_err(Error::Pjrt)
        })?;
        let buffers = xs
            .iter()
            .map(Tensor::to_pjrt_buffer)
            .collect::<Result<Vec<_>>>()?;
        program
            .run_buffers(&buffers)
            .map_err(Error::Pjrt)?
            .into_iter()
            .map(Tensor::from_pjrt_buffer)
            .collect()
    }
}

impl FrozenProgram {
    // Find primal values used by a local pullback. During replay we also
    // need the transitive inputs of the next iteration's live state.
    pub(crate) fn residual_slots(&self, carry: usize, replay: bool) -> Vec<usize> {
        let mut live = vec![false; carry];
        loop {
            let inputs = self.required_inputs(&live);
            let mut changed = false;
            for i in 0..carry {
                if inputs[i] && !live[i] && self.outputs[i] != i {
                    live[i] = true;
                    changed = true;
                }
            }
            if !replay || !changed {
                break;
            }
        }
        (0..carry).filter(|&i| live[i]).collect()
    }

    fn required_inputs(&self, outputs: &[bool]) -> Vec<bool> {
        use crate::OpId::*;
        let mut needed = vec![false; self.specs.len()];
        for (&i, &live) in self.outputs.iter().zip(outputs) {
            needed[i] |= live;
        }
        for step in self.steps.iter().rev() {
            if let Instruction::Region {
                control,
                inputs,
                results,
                ..
            } = step
            {
                let uses = control.required_inputs(&needed[results.clone()]);
                for (&i, live) in inputs.iter().zip(uses) {
                    needed[i] |= live;
                }
                continue;
            }
            if let Instruction::Primitive(s) = step
                && !s.results.clone().any(|i| needed[i])
            {
                match s.op {
                    ScatterNd | DynamicSlice | GatherNd => {
                        needed[s.inputs[1]] = true;
                        continue;
                    }
                    WhereCond => {
                        needed[s.inputs[0]] = true;
                        continue;
                    }
                    Add | Sub | Neg | BroadcastAdd | BroadcastSub => continue,
                    _ if s.op.primitive().jvp_kind == crate::JvpKind::Linear
                        && s.inputs.iter().all(|&i| self.specs[i].dtype.is_float()) =>
                    {
                        continue;
                    }
                    _ => {}
                }
            }
            // Preserve all dependencies of checked and unknown operations.
            for &input in step.inputs() {
                needed[input] = true;
            }
        }
        needed.truncate(self.inputs);
        needed
    }

    // Only speculate total operations on inactive lanes. A counted scan
    // always executes the same steps for all lanes, including checked writes.
    pub(crate) fn can_vectorize(&self, uniform: bool) -> bool {
        use crate::OpId::*;
        self.steps.iter().all(|op| {
            let Instruction::Primitive(s) = op else {
                return false;
            };
            match s.op {
                Add | Sub | Mul | Neg | Eq | Ne | Lt | Le | Gt | Ge | AddScalar | SubScalar
                | MulScalar | LtScalar | LeScalar | GtScalar | GeScalar | EqScalar | NeScalar
                | WhereCond | Reshape | Exp | Sqrt | Log | Minimum | Maximum | Squeeze
                | Unsqueeze | BroadcastAs | BroadcastAdd | BroadcastSub | BroadcastMul
                | BroadcastMinimum | BroadcastMaximum | Square | Abs | Expm1 | Log1p | Floor
                | Ceil | Trunc | Sign | Recip | Rsqrt => true,
                Div | BroadcastDiv => uniform || self.specs[s.inputs[0]].dtype.is_float(),
                DynamicSlice | ScatterNd | GatherNd => uniform,
                _ => false,
            }
        })
    }
}

// Keep higher-order instructions self-contained in the dialect. The two
// blocks take explicit arguments followed by their own capture operands.
impl Control {
    fn emit(
        &self,
        ctx: &mut Context,
        types: Vec<TypeHandle>,
        args: Vec<Value>,
    ) -> Result<Ptr<Operation>> {
        let name = match self.kind {
            RegionPrimitive::Cond => dialect::Cond::get_concrete_op_info(),
            RegionPrimitive::While { .. } => dialect::While::get_concrete_op_info(),
            RegionPrimitive::Scan { .. } => dialect::Scan::get_concrete_op_info(),
        };
        let ptr = Operation::new(ctx, name, types, args, vec![], 2);
        {
            let mut op = ptr.deref_mut(ctx);
            op.attributes.set(ident!("carry"), Slot(self.carry()));
            op.attributes
                .set(ident!("first_captures"), Slot(self.a.captures()));
            if self.checkpoint {
                op.attributes.set(ident!("checkpoint"), Slot(1));
            }
            match self.kind {
                RegionPrimitive::While { max_steps: Some(n) } => {
                    op.attributes.set(ident!("max_steps"), Slot(n));
                }
                RegionPrimitive::Scan { length } => {
                    op.attributes.set(ident!("length"), Slot(length));
                }
                _ => {}
            }
        }
        for (i, region) in [&self.a, &self.b].iter().enumerate() {
            let parent = ptr.deref(ctx).get_region(i);
            let types = region
                .signature
                .inputs
                .iter()
                .map(|s| tensor_type(ctx, s))
                .collect();
            let block = pliron::basic_block::BasicBlock::new(ctx, None, types);
            block.insert_at_back(parent, ctx);
            let mut values = block.deref(ctx).arguments().collect::<Vec<_>>();
            let p = &region.program;
            for step in &p.steps {
                let args = step.inputs().iter().map(|&j| values[j]).collect();
                let types = step
                    .results()
                    .map(|j| tensor_type(ctx, &p.specs[j]))
                    .collect();
                let child = match step {
                    Instruction::Region { control, .. } => control.emit(ctx, types, args)?,
                    Instruction::Primitive(s) => {
                        let ir =
                            s.op.primitive()
                                .ir
                                .ok_or_else(|| invalid("missing region operation"))?;
                        let child = (ir.build)(ctx, types, args);
                        child.deref_mut(ctx).attributes = dialect::attributes(&s.params)?;
                        child
                    }
                };
                child.insert_at_back(block, ctx);
                values.extend(child.deref(ctx).results());
            }
            let out = p.outputs.iter().map(|&j| values[j]).collect();
            Operation::new(ctx, Return::get_concrete_op_info(), vec![], out, vec![], 0)
                .insert_at_back(block, ctx);
        }
        Ok(ptr)
    }

    pub(super) fn decode(
        p: &Program,
        ptr: Ptr<Operation>,
        args: &[usize],
        specs: &[TensorSpec],
    ) -> Result<Self> {
        let ctx = &p.ctx;
        let op = ptr.deref(ctx);
        if op.num_regions() != 2 {
            return Err(invalid("expected two control flow regions"));
        }
        let kind = if Operation::get_op::<dialect::Cond>(ptr, ctx).is_some() {
            RegionPrimitive::Cond
        } else if Operation::get_op::<dialect::Scan>(ptr, ctx).is_some() {
            RegionPrimitive::Scan {
                length: op
                    .attributes
                    .get::<Slot>(&ident!("length"))
                    .ok_or_else(|| invalid("missing scan length"))?
                    .0,
            }
        } else if Operation::get_op::<dialect::While>(ptr, ctx).is_some() {
            RegionPrimitive::While {
                max_steps: op.attributes.get::<Slot>(&ident!("max_steps")).map(|s| s.0),
            }
        } else {
            return Err(invalid("unexpected nested operation"));
        };
        let n = op
            .attributes
            .get::<Slot>(&ident!("carry"))
            .ok_or_else(|| invalid("missing carry count"))?
            .0;
        let a = op
            .attributes
            .get::<Slot>(&ident!("first_captures"))
            .ok_or_else(|| invalid("missing region captures"))?
            .0;
        if n == 0
            || n > args.len()
            || a > args.len() - n
            || matches!(kind, RegionPrimitive::Cond) && n != 1
        {
            return Err(invalid("invalid region operand counts"));
        }
        let arity = if matches!(kind, RegionPrimitive::Cond) {
            0
        } else {
            n
        };
        let read = |index, cap: &[usize]| -> Result<Region> {
            let inputs = args[..arity]
                .iter()
                .chain(cap)
                .map(|&j| specs[j].clone())
                .collect::<Vec<_>>();
            let parent = op.get_region(index).deref(ctx);
            let mut blocks = parent.iter(ctx);
            let block = blocks
                .next()
                .ok_or_else(|| invalid("missing region block"))?;
            if blocks.next().is_some() {
                return Err(invalid("expected a single region block"));
            }
            let program = p.plan_block(block, &inputs, None, false)?;
            let outputs = program.outputs().cloned().collect();
            Ok(Region {
                arity,
                signature: RegionSignature { inputs, outputs },
                program: Arc::new(program),
            })
        };
        Ok(Self {
            kind,
            a: read(0, &args[n..n + a])?,
            b: read(1, &args[n + a..])?,
            checkpoint: op.attributes.get::<Slot>(&ident!("checkpoint")).is_some(),
        })
    }
}

/// Mapping from a parent SSA slot to an explicit child block argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionCapture {
    pub parent_slot: usize,
    pub input: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionRole {
    Condition,
    Body,
    TrueBranch,
    FalseBranch,
}

/// One child block of a higher-order instruction. The child program takes
/// carry leaves followed by captures, and returns a flat sequence of tensors.
#[derive(Clone)]
pub struct NestedRegion {
    pub instruction: usize,
    pub primitive: RegionPrimitive,
    pub role: RegionRole,
    pub signature: RegionSignature,
    pub captures: Vec<RegionCapture>,
    pub checkpoint: bool,
    pub program: Arc<FrozenProgram>,
}

impl FrozenProgram {
    /// Immediate children in instruction order. Recurse via each child's program.
    pub fn regions(&self) -> Vec<NestedRegion> {
        let mut regions = Vec::new();
        for (instruction, step) in self.steps.iter().enumerate() {
            let Instruction::Region {
                control, inputs, ..
            } = step
            else {
                continue;
            };
            let (_, a, b) = control.split(inputs);
            let (first, second) = match control.kind {
                RegionPrimitive::Cond => (RegionRole::TrueBranch, RegionRole::FalseBranch),
                _ => (RegionRole::Condition, RegionRole::Body),
            };
            for (region, role, args) in [(&control.a, first, a), (&control.b, second, b)] {
                regions.push(NestedRegion {
                    instruction,
                    primitive: control.kind,
                    role,
                    signature: region.signature.clone(),
                    captures: args
                        .iter()
                        .enumerate()
                        .map(|(i, &parent_slot)| RegionCapture {
                            parent_slot,
                            input: region.arity + i,
                        })
                        .collect(),
                    checkpoint: control.checkpoint,
                    program: region.program.clone(),
                });
            }
        }
        regions
    }
}

impl Program {
    /// Verify the dialect and expose the same regions as the frozen plan.
    pub fn regions(&self) -> Result<Vec<NestedRegion>> {
        Ok(self.freeze()?.regions())
    }
}

impl Control {
    fn required_inputs(&self, outputs: &[bool]) -> Vec<bool> {
        if matches!(self.kind, RegionPrimitive::Cond) {
            // The predicate determines which pullback runs. Each branch
            // has a separate capture list in the parent instruction.
            return [
                vec![true],
                self.a.program.required_inputs(outputs),
                self.b.program.required_inputs(outputs),
            ]
            .concat();
        }
        let n = self.carry();
        let predicate = self.a.program.required_inputs(&[true]);
        let mut live = outputs.to_vec();
        for i in 0..n {
            live[i] |= predicate[i];
        }
        // Values can move between leaves across iterations. Include the
        // zero-trip identity and iterate to a fixed point over back edges.
        loop {
            let body = self.b.program.required_inputs(&live);
            let mut changed = false;
            for i in 0..n {
                if body[i] && !live[i] {
                    live[i] = true;
                    changed = true;
                }
            }
            if !changed {
                return [live.as_slice(), &predicate[n..], &body[n..]].concat();
            }
        }
    }
}
