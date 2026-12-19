//! Closed, typed subprograms. Region arguments consist of carry leaves
//! followed by the live lexical captures, in first-use order.
use super::*;
use crate::{DType, Device, backend::xla};
use std::{
    ops::Range,
    sync::{Arc, LazyLock},
};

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

pub(crate) struct RegionCapture {
    pub region: Region,
    pub values: Vec<Tensor>,
}
impl Region {
    pub fn trace(
        specs: &[TensorSpec],
        f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    ) -> Result<RegionCapture> {
        let p = trace_region(TransformKind::Ir, f, specs, None, true)?;
        verify_operation(p.root, &p.ctx).map_err(|e| Error::Ir(e.disp(&p.ctx).to_string()))?;
        let plan = p.plan(None, true)?;
        let signature = RegionSignature {
            inputs: plan.inputs().to_vec(),
            outputs: p.outputs,
        };
        Ok(RegionCapture {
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

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Cond,
    While { max_steps: Option<usize> },
    Scan { length: usize },
}

#[derive(Clone)]
pub(crate) struct Control {
    pub kind: Kind,
    pub a: Region,
    pub b: Region,
    pub checkpoint: bool,
}
impl Control {
    pub fn carry(&self) -> usize {
        if matches!(self.kind, Kind::Cond) {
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
            let explicit = if matches!(self.kind, Kind::Cond) {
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
            Kind::Cond => {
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
                if out != carry {
                    return Err(invalid("loop carry must retain shape, dtype and device"));
                }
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
                let name = match self.kind {
                    Kind::Cond => dialect::Cond::get_concrete_op_info(),
                    Kind::While { .. } => dialect::While::get_concrete_op_info(),
                    Kind::Scan { .. } => dialect::Scan::get_concrete_op_info(),
                };
                let ptr = Operation::new(ctx, name, types, args, vec![], 0);
                ptr.deref_mut(ctx)
                    .attributes
                    .set(ident!("slot"), Slot(builder.program.regions.len()));
                builder.program.regions.insert(ptr, self.clone());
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
    // A write-only output accumulator never contributes its previous value
    // to the local pullback. Saving it at every step would cost O(n²).
    pub(crate) fn needs_residual(&self, i: usize) -> bool {
        if self.outputs[i] == i {
            return false;
        }
        let mut slot = i;
        for op in &self.steps {
            if !op.inputs().contains(&slot) {
                continue;
            }
            match op {
                Instruction::Primitive(s)
                    if matches!(s.params, OpParams::ScatterNd { add: false })
                        && s.inputs[0] == slot
                        && !s.inputs[1..].contains(&slot)
                        && !self.outputs.contains(&slot) =>
                {
                    slot = s.results.start
                }
                _ => return true,
            }
        }
        self.outputs
            .iter()
            .enumerate()
            .any(|(j, &out)| out == slot && (j != i || slot == i))
    }
    // Only speculate total operations on inactive lanes. A counted scan
    // always executes the same steps for all lanes, including checked writes.
    pub(crate) fn can_vectorize(&self, uniform: bool) -> bool {
        use OpId::*;
        self.steps.iter().all(|op| {
            let Instruction::Primitive(s) = op else {
                return false;
            };
            match s.op {
                Add | Sub | Mul | Neg | Eq | Ne | Lt | Le | Gt | Ge | AddScalar | SubScalar
                | MulScalar | LtScalar | LeScalar | GtScalar | GeScalar | EqScalar | NeScalar
                | WhereCond | Reshape | Exp | Sqrt | Log | Minimum | Maximum | Squeeze
                | Unsqueeze | BroadcastAs => true,
                DynamicSlice | ScatterNd => uniform,
                _ => false,
            }
        })
    }
}
