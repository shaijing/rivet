//! Host code and the exact validated program used to produce it are inseparable.
mod donation;
mod regions;
use super::{
    Primitive, Program, TensorSpec,
    codegen::{self, KernelSource},
    native::{self, Kernel},
};
use crate::{
    Error, Result, Tensor,
    autograd::{
        self, VjpRule,
        graph::{Node, SavedTensor},
        rules,
    },
};
pub(super) use donation::Donation;
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct CompiledProgram(Arc<Executable>);
enum HostKernel {
    Flat(Kernel),
    Regions(regions::Plan),
}
impl std::fmt::Debug for CompiledProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledProgram")
            .field("loops", &self.loop_count())
            .finish_non_exhaustive()
    }
}
struct Executable {
    signature: super::FrozenProgram,
    program: Program,
    lifted: Option<(Program, Vec<super::RandomDraw>)>,
    kernel: HostKernel,
    pointwise: bool,
    code: KernelSource,
    outputs: Vec<TensorSpec>,
    paths: Vec<Vec<bool>>,
    derivatives: Vec<Derivatives>,
}

#[derive(Default)]
struct Derivatives {
    maps: Mutex<std::collections::HashMap<Option<Vec<bool>>, CompiledProgram>>,
}

// A stop or an unused argument must not acquire a synthetic reverse edge.
pub(super) fn dependencies(p: &Program, root: usize) -> Vec<bool> {
    let mut live = vec![false; p.body.uses.len()];
    live[root] = true;
    for (i, step) in p.body.steps.iter().enumerate().rev() {
        if live[p.body.inputs.len() + i]
            && step.spec.dtype.is_float()
            && !matches!(
                step.op,
                Primitive::StopGradient
                    | Primitive::Less
                    | Primitive::Eq
                    | Primitive::Ne
                    | Primitive::Le
                    | Primitive::Ge
                    | Primitive::LoopIndex
            )
        {
            for &id in &step.args {
                live[id] |= p.spec(id).dtype.is_float();
            }
        }
    }
    live.truncate(p.body.inputs.len());
    live
}

impl Program {
    /// Compile to native CPU loops. Requires clang on the host.
    pub fn compile(&self) -> Result<CompiledProgram> {
        self.freeze(false)?.compile()
    }
}
impl super::FrozenProgram {
    pub fn compile(&self) -> Result<CompiledProgram> {
        let program = self.restore()?.inline_remat()?.optimized()?;
        check(&program)?;

        // A draw is effect-free for a fixed stream, but enclosing maps or
        // checkpoints choose that stream per invocation. Pass samples as
        // hidden inputs and save them for the adjoint, never in the cache.
        let lifted = lift_draws(&program)?;
        let native = lifted.as_ref().map_or(&program, |(p, _)| p);
        let (kernel, code) = if native
            .body
            .steps
            .iter()
            .any(|s| matches!(s.op, Primitive::Loop(_)))
        {
            let (plan, code) = regions::Plan::compile(native)?;
            (HostKernel::Regions(plan), code)
        } else {
            let code = codegen::emit(native)?;
            // SAFETY: only typed program instructions reach emit. The compiler
            // receives no foreign source, names, paths, or function pointers.
            let kernel = unsafe { Kernel::compile(&code.source)? };
            (HostKernel::Flat(kernel), code)
        };
        let paths = native
            .body
            .outputs
            .iter()
            .map(|&id| dependencies(native, id))
            .collect();
        let outputs = program.output_specs();
        let derivatives = outputs.iter().map(|_| Derivatives::default()).collect();
        let pointwise = lifted.is_none() && donation::pointwise(&program, &code);
        Ok(CompiledProgram(Arc::new(Executable {
            signature: self.clone(),
            pointwise,
            program,
            lifted,
            kernel,
            outputs,
            paths,
            derivatives,
            code,
        })))
    }
}

impl CompiledProgram {
    pub fn program(&self) -> &Program {
        &self.0.program
    }
    pub fn loop_count(&self) -> usize {
        self.0.code.loops
    }
    pub fn scratch_bytes(&self) -> usize {
        self.0.code.scratch_bytes
    }
    pub fn source(&self) -> &str {
        &self.0.code.source
    }
    /// Relocatable object for the host ABI. Constants follow the dynamic
    /// inputs in [Program::residuals] order.
    pub fn export_object(&self) -> Result<Vec<u8>> {
        if matches!(self.0.kernel, HostKernel::Regions(_)) {
            return Err(Error::Compilation(
                "loop kernels require host control flow".into(),
            ));
        }
        if self.0.lifted.is_some() {
            return Err(Error::Compilation(
                "random programs require a runtime stream for each invocation".into(),
            ));
        }
        native::compile_object(self.source())
    }

    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.check_inputs(inputs)?;
        self.run_checked(inputs)
    }

    fn check_inputs(&self, inputs: &[Tensor]) -> Result<()> {
        let expected = self.0.signature.inputs();
        if inputs.len() != expected.len() {
            return Err(Error::InvalidArgument {
                op: "jit",
                reason: "wrong number of compiled inputs",
            });
        }
        for (s, t) in expected.iter().zip(inputs) {
            s.check(t)?;
        }
        Ok(())
    }

    fn run_checked(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let p = self.program();
        if let Some((native, draws)) = &self.0.lifted {
            let mut expanded = inputs.to_vec();
            for draw in draws {
                expanded.push(draw.materialize()?);
            }
            return self.run_native(native, &expanded);
        }
        self.run_native(p, inputs)
    }

    fn execute_kernel(
        &self,
        p: &Program,
        inputs: &[Tensor],
        donor: Option<Donation>,
    ) -> Result<Vec<Tensor>> {
        let HostKernel::Flat(kernel) = &self.0.kernel else {
            unreachable!("flat kernel required")
        };
        let mut all = inputs.to_vec();
        all.extend(p.residuals().map(|(_, t)| t.clone()));
        // SAFETY: the executable owns its immutable argument and output
        // metadata and scratch layout. Every dynamic argument has just
        // been checked. Residuals are those of this exact compiled program.
        // The emitter writes every nonempty output before returning.
        // Donation can only be constructed after the single-loop access
        // proof and exclusive transfer. Its slot is absent from all and
        // reinserted at the original ABI position by the native runtime.
        unsafe { kernel.run(&all, &self.0.outputs, self.scratch_bytes(), donor) }
    }

    fn run_native(&self, p: &Program, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        if let HostKernel::Regions(plan) = &self.0.kernel {
            return plan.run(p, inputs);
        }
        let values = self.execute_kernel(p, inputs, None)?;
        autograd::checkpoint::check_capture(inputs.iter())?;
        if !autograd::is_grad_enabled() || !inputs.iter().any(Tensor::requires_grad) {
            return Ok(values);
        }
        let saved: Arc<[Arc<SavedTensor>]> = inputs
            .iter()
            .map(|x| x.save_value("jit"))
            .collect::<Result<_>>()?;
        values
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let mask = &self.0.paths[index];
                value.record_inputs(
                    inputs.iter().zip(mask).map(|(x, &keep)| keep.then_some(x)),
                    |_| {
                        Ok(VjpRule::Compiled(CompiledRule::Host(HostRule {
                            kernel: self.clone(),
                            index,
                            saved: saved.clone(),
                        })))
                    },
                )
            })
            .collect()
    }

    fn derivative(&self, index: usize, active: Option<Vec<bool>>) -> Result<Self> {
        let cache = &self.0.derivatives[index];
        let mut slot = cache
            .maps
            .lock()
            .map_err(|_| Error::Compilation("derivative cache poisoned".into()))?;
        if let Some(compiled) = slot.get(&active) {
            return Ok(compiled.clone());
        }
        // The lock guards only native lowering, never user callbacks or
        // execution. A failed build leaves the slot empty for a retry.
        let p = self.0.lifted.as_ref().map_or(self.program(), |(p, _)| p);
        let local = p.pruned_outputs(&[p.outputs()[index]]);
        let differentiated = if let Some(mask) = &active {
            let tangent = local.jvp_active(mask)?;
            tangent.pruned_outputs(&tangent.outputs()[1..])
        } else {
            local.vjp()?
        };
        let compiled = differentiated.compile()?;
        slot.insert(active, compiled.clone());
        Ok(compiled)
    }
}

#[derive(Clone)]
pub(crate) struct HostRule {
    kernel: CompiledProgram,
    index: usize,
    saved: Arc<[Arc<SavedTensor>]>,
}

impl HostRule {
    fn primals(&self, node: &Node) -> Result<Vec<Tensor>> {
        self.saved
            .iter()
            .enumerate()
            .map(|(i, t)| rules::project_input(node, t, i))
            .collect()
    }
    pub(crate) fn apply(&self, node: &Node, seed: &Tensor) -> Result<Vec<Tensor>> {
        let mut args = self.primals(node)?;
        args.push(seed.clone());
        self.kernel.derivative(self.index, None)?.run(&args)
    }
    pub(crate) fn push(&self, node: &Node, ds: &[Option<&Tensor>]) -> Result<Tensor> {
        let mut args = self.primals(node)?;
        let active = ds.iter().map(Option::is_some).collect();
        args.extend(ds.iter().filter_map(|d| d.cloned()));
        Ok(self
            .kernel
            .derivative(self.index, Some(active))?
            .run(&args)?
            .remove(0))
    }
    pub(crate) fn bytes(&self) -> usize {
        self.saved
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                !self.saved[..*i]
                    .iter()
                    .any(|v| Arc::ptr_eq(&v.storage, &t.storage))
            })
            .map(|(_, t)| {
                t.storage
                    .len()
                    .saturating_mul(t.storage.dtype().size_in_bytes())
            })
            .fold(0, usize::saturating_add)
    }
}

fn lift_draws(p: &Program) -> Result<Option<(Program, Vec<super::RandomDraw>)>> {
    let draws = p
        .body
        .steps
        .iter()
        .filter_map(|s| match &s.op {
            Primitive::Random(draw) => Some(draw.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if draws.is_empty() {
        return Ok(None);
    }
    let n = p.body.inputs.len();
    let mut input = p.body.inputs.clone();
    input.extend(draws.iter().map(|d| d.spec().clone()));
    let mut next = n;
    let remap = |id: usize| if id < n { id } else { id + draws.len() };
    let mut trace = super::Trace::new(&input)?;
    for group in p.groups() {
        let step = &group[0];
        if matches!(step.op, Primitive::Random(_)) {
            trace.push(Primitive::StopGradient, &[next], &step.spec)?;
            next += 1;
        } else {
            let args = step.args.iter().copied().map(remap).collect::<Vec<_>>();
            trace.push_group(group, &args)?;
        }
    }
    let native = trace.finish(
        input,
        &p.outputs().iter().copied().map(remap).collect::<Vec<_>>(),
    )?;
    Ok(Some((native, draws)))
}

#[derive(Clone)]
pub(crate) enum CompiledRule {
    Host(HostRule),
    #[cfg(feature = "nvidia-cuda")]
    Cuda(super::cuda::CudaRule),
    #[cfg(feature = "nvidia-cuda")]
    CudaFft(crate::cuda_backend::CudaFftRule),
}
impl CompiledRule {
    pub(crate) fn apply(&self, node: &Node, seed: &Tensor) -> Result<Vec<Tensor>> {
        match self {
            Self::Host(r) => r.apply(node, seed),
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(r) => r.apply(node, seed),
            #[cfg(feature = "nvidia-cuda")]
            Self::CudaFft(r) => r.apply(seed),
        }
    }
    pub(crate) fn push(&self, node: &Node, ds: &[Option<&Tensor>]) -> Result<Tensor> {
        match self {
            Self::Host(r) => r.push(node, ds),
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(r) => r.push(node, ds),
            #[cfg(feature = "nvidia-cuda")]
            Self::CudaFft(r) => r.push(ds),
        }
    }
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Host(r) => r.bytes(),
            #[cfg(feature = "nvidia-cuda")]
            Self::Cuda(r) => r.bytes(),
            #[cfg(feature = "nvidia-cuda")]
            Self::CudaFft(r) => r.bytes(),
        }
    }
}

#[cfg(feature = "nvidia-cuda")]
impl VjpRule {
    pub(crate) fn cuda_fft(rule: crate::cuda_backend::CudaFftRule) -> Self {
        Self::Compiled(CompiledRule::CudaFft(rule))
    }
}

impl HostRule {
    /// Recover only the selected output path and the actual differentiable
    /// primals. Random draws were already lifted into saved argument slots.
    pub(super) fn frozen_inputs(&self, node: &Node) -> Result<(Program, Vec<Tensor>)> {
        let p = self
            .kernel
            .0
            .lifted
            .as_ref()
            .map_or(self.kernel.program(), |(p, _)| p);
        let local = p.pruned_outputs(&[p.outputs()[self.index]]);
        Ok((local, self.primals(node)?))
    }
}

pub(super) fn check(p: &Program) -> Result<()> {
    for s in &p.body.steps {
        if let Primitive::Loop(l) = &s.op {
            for region in l.regions.iter() {
                check(&region.inline_remat()?.optimized()?)?
            }
        }
    }
    codegen::check(p)
}
