//! Host code and the exact validated program used to produce it are inseparable.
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
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct CompiledProgram(Arc<Executable>);
struct Executable {
    program: Program,
    kernel: Kernel,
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
fn dependencies(p: &Program, root: usize) -> Vec<bool> {
    let mut live = vec![false; p.uses.len()];
    live[root] = true;
    for (i, step) in p.steps.iter().enumerate().rev() {
        if live[p.inputs.len() + i] && !matches!(step.op, Primitive::StopGradient) {
            for &id in &step.args {
                live[id] = true;
            }
        }
    }
    live.truncate(p.inputs.len());
    live
}

impl Program {
    /// Compile to native CPU loops. Requires clang on the host.
    pub fn compile(&self) -> Result<CompiledProgram> {
        let program = self.optimized()?;
        let code = codegen::emit(&program)?;
        // SAFETY: only typed program instructions reach emit. The compiler
        // receives no foreign source, names, paths, or function pointers.
        let kernel = unsafe { Kernel::compile(&code.source)? };
        let paths = program
            .outputs
            .iter()
            .map(|&id| dependencies(&program, id))
            .collect();
        let outputs = program.output_specs();
        let derivatives = outputs.iter().map(|_| Derivatives::default()).collect();
        Ok(CompiledProgram(Arc::new(Executable {
            program,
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
        native::compile_object(self.source())
    }

    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let p = self.program();
        if inputs.len() != p.inputs.len() {
            return Err(Error::InvalidArgument {
                op: "jit",
                reason: "wrong number of compiled inputs",
            });
        }
        for (s, t) in p.inputs.iter().zip(inputs) {
            s.check(t)?;
        }
        let mut all = inputs.to_vec();
        all.extend(p.residuals().map(|(_, t)| t.clone()));
        // SAFETY: the executable owns its immutable argument and output
        // metadata and scratch layout. Every dynamic argument has just
        // been checked. Residuals are those of this exact compiled program.
        // The emitter writes every nonempty output before returning.
        let values = unsafe {
            self.0
                .kernel
                .run(&all, &self.0.outputs, self.scratch_bytes())?
        };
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
                        Ok(VjpRule::Compiled(CompiledRule {
                            kernel: self.clone(),
                            index,
                            saved: saved.clone(),
                        }))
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
        let p = self.program();
        let local =
            Program::new(p.inputs.clone(), p.steps.clone(), vec![p.outputs[index]]).pruned();
        let differentiated = if let Some(mask) = &active {
            let mut tangent = local.jvp_active(mask)?;
            tangent.outputs.remove(0);
            tangent
        } else {
            local.vjp()?
        };
        let compiled = differentiated.compile()?;
        slot.insert(active, compiled.clone());
        Ok(compiled)
    }
}

#[derive(Clone)]
pub(crate) struct CompiledRule {
    kernel: CompiledProgram,
    index: usize,
    saved: Arc<[Arc<SavedTensor>]>,
}

impl CompiledRule {
    fn primals(&self, node: &Node) -> Result<Vec<Tensor>> {
        self.saved
            .iter()
            .enumerate()
            .map(|(i, t)| rules::project_input(node, t, i))
            .collect()
    }
    pub(in crate::autograd) fn apply(&self, node: &Node, seed: &Tensor) -> Result<Vec<Tensor>> {
        let mut args = self.primals(node)?;
        args.push(seed.clone());
        self.kernel.derivative(self.index, None)?.run(&args)
    }
    pub(in crate::autograd) fn push(&self, node: &Node, ds: &[Option<&Tensor>]) -> Result<Tensor> {
        let mut args = self.primals(node)?;
        let active = ds.iter().map(Option::is_some).collect();
        args.extend(ds.iter().filter_map(|d| d.cloned()));
        Ok(self
            .kernel
            .derivative(self.index, Some(active))?
            .run(&args)?
            .remove(0))
    }
    pub(in crate::autograd) fn bytes(&self) -> usize {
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
