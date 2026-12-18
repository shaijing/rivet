//! Per-function specialization and composition with outer transforms.
use crate::{CacheInfo, Error, Result, XlaBuffer, XlaClient, XlaExecutable, cache::Cache};
use once_cell::sync::OnceCell;
use rivet_core::{DeviceLocation, DiffValue, FrozenProgram, Tensor, TensorSpec, ir::trace_jit};
use std::{cell::RefCell, sync::Arc};

struct Specialization<M> {
    plan: FrozenProgram,
    output: M,
    executable: OnceCell<XlaExecutable>,
}

thread_local! {
    static TRACING: RefCell<Vec<usize>> = const {RefCell::new(Vec::new())};
}
struct TraceGuard;
impl Drop for TraceGuard {
    fn drop(&mut self) {
        TRACING.with_borrow_mut(|s| s.pop());
    }
}

enum Clients {
    Fixed(XlaClient),
    // Keep compilation caches separate for each inferred PJRT target.
    Automatic(Cache<DeviceLocation, XlaClient>),
}

impl Clients {
    fn compile(&self, plan: &FrozenProgram) -> Result<XlaExecutable> {
        match self {
            Self::Fixed(client) => client.compile_frozen(plan),
            Self::Automatic(clients) => {
                let location = plan
                    .inputs()
                    .iter()
                    .find(|s| !s.device.is_native_cpu())
                    .map_or(DeviceLocation::Cpu, |s| s.device.location());
                let client = clients.get(&location, || match location {
                    DeviceLocation::Cpu => XlaClient::cpu(),
                    DeviceLocation::Cuda(i) => XlaClient::cuda(i),
                })?;
                client.compile_frozen(plan)
            }
        }
    }
}

/// A single function's signature cache. Bindings can retain output container
/// metadata alongside each plan. Use a separate instance for each callback.
pub struct JitCache<M> {
    clients: Clients,
    plans: Cache<Vec<TensorSpec>, Specialization<M>>,
}
impl<M> Default for JitCache<M> {
    /// Infer a target per specialization without initializing a PJRT runtime
    /// during decoration or nested transformation.
    fn default() -> Self {
        Self {
            clients: Clients::Automatic(Cache::new()),
            plans: Cache::new(),
        }
    }
}

impl<M: Clone> JitCache<M> {
    pub fn new(client: XlaClient) -> Self {
        Self {
            clients: Clients::Fixed(client),
            plans: Cache::new(),
        }
    }
    pub fn cache_info(&self) -> CacheInfo {
        self.plans.info()
    }
    pub fn clear_cache(&self) {
        self.plans.clear()
    }

    pub fn run(
        &self,
        inputs: &[Tensor],
        trace: impl FnOnce(&[Tensor]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<(Vec<Tensor>, M)> {
        // Native host operands can be uploaded. Never silently move an
        // existing device allocation to a different PJRT target.
        let mut target = match &self.clients {
            Clients::Fixed(c) => Some(c.device().location()),
            Clients::Automatic(_) => None,
        };
        let mut specs = Vec::with_capacity(inputs.len());
        for x in inputs {
            if !x.device().is_native_cpu() {
                let location = x.device().location();
                if *target.get_or_insert(location) != location {
                    return Err(Error::DeviceMismatch);
                }
            }
            specs.push(x.spec().clone());
        }
        let nested = inputs.iter().any(Tensor::is_tracer);
        let entry = self.specialize(specs, nested, || Ok(inputs.to_vec()), trace)?;
        let values = if nested {
            // Rebind the stored primitives so AD or a surrounding trace sees
            // the whole function. PJRT accepts only concrete inputs.
            entry.plan.eval(inputs)?
        } else {
            entry
                .executable
                .get_or_try_init(|| self.clients.compile(&entry.plan))?
                .run(inputs)?
        };
        Ok((values, entry.output.clone()))
    }

    pub fn run_buffers(
        &self,
        inputs: &[XlaBuffer],
        trace: impl FnOnce(&[Tensor]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<(Vec<XlaBuffer>, M)> {
        let entry = self.buffer_entry(inputs, trace)?;
        let values = entry
            .executable
            .get_or_try_init(|| self.clients.compile(&entry.plan))?
            .run_buffers(inputs)?;
        Ok((values, entry.output.clone()))
    }

    pub fn run_buffers_donating(
        &self,
        inputs: &mut [XlaBuffer],
        donate_argnums: &[usize],
        trace: impl FnOnce(&[Tensor]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<(Vec<XlaBuffer>, M)> {
        let entry = self.buffer_entry(inputs, trace)?;
        let values = entry
            .executable
            .get_or_try_init(|| self.clients.compile(&entry.plan))?
            .run_buffers_donating(inputs, donate_argnums)?;
        Ok((values, entry.output.clone()))
    }

    fn buffer_entry(
        &self,
        inputs: &[XlaBuffer],
        trace: impl FnOnce(&[Tensor]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<Arc<Specialization<M>>> {
        for (i, x) in inputs.iter().enumerate() {
            x.buffer()?;
            let valid = match &self.clients {
                Clients::Fixed(client) => x.matches(&client.target),
                Clients::Automatic(_) => x.spec().device == inputs[0].spec().device,
            };
            if !valid {
                return Err(Error::BufferInput(i));
            }
        }
        let specs = inputs.iter().map(|x| x.spec().clone()).collect();
        self.specialize(
            specs,
            false,
            || inputs.iter().map(XlaBuffer::to_device_tensor).collect(),
            trace,
        )
    }

    fn specialize(
        &self,
        specs: Vec<TensorSpec>,
        nested: bool,
        runtime: impl FnOnce() -> Result<Vec<Tensor>>,
        trace: impl FnOnce(&[Tensor]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<Arc<Specialization<M>>> {
        let id = std::ptr::from_ref(self) as usize;
        if TRACING.with_borrow(|s| s.contains(&id)) {
            return Err(Error::RecursiveJit);
        }
        let cpu = !nested
            && specs
                .iter()
                .all(|s| s.device.location() == DeviceLocation::Cpu)
            && !matches!(&self.clients, Clients::Fixed(c) if c.device().location() != DeviceLocation::Cpu);
        // A value-dependent trace belongs to this invocation. Return it
        // outside the signature cache. The client still caches compiled
        // modules by content, including the specialized output shapes.
        let build = || -> Result<_> {
            TRACING.with_borrow_mut(|s| s.push(id));
            let _guard = TraceGuard;
            let mut output = None;
            let callback = |xs: &[Tensor]| {
                let (ys, meta) = trace(xs)?;
                output = Some(meta);
                Ok(ys)
            };
            let (plan, dynamic) = if cpu {
                rivet_core::ir::trace_cpu_call(callback, &runtime()?)?
            } else {
                (trace_jit(callback, &specs)?, false)
            };
            let executable = if nested {
                OnceCell::new()
            } else {
                OnceCell::with_value(self.clients.compile(&plan)?)
            };
            Ok((
                Specialization {
                    plan,
                    output: output.expect("successful trace"),
                    executable,
                },
                dynamic,
            ))
        };
        enum Uncached<M> {
            Invocation(Arc<Specialization<M>>),
            Failure(Error),
        }
        match self.plans.get(&specs, || match build() {
            Ok((entry, false)) => Ok(entry),
            Ok((entry, true)) => Err(Uncached::Invocation(Arc::new(entry))),
            Err(e) => Err(Uncached::Failure(e)),
        }) {
            Ok(entry) | Err(Uncached::Invocation(entry)) => Ok(entry),
            Err(Uncached::Failure(e)) => Err(e),
        }
    }
}

/// A lazy compiled function. Captures are fixed until the next trace.
pub struct Jit<F> {
    f: F,
    cache: JitCache<()>,
}

/// Infer the PJRT target from the input devices for each specialization.
/// Native CPU inputs default to CPU. Explicit clients pin the target.
pub fn jit<F, O>(f: F) -> Result<Jit<F>>
where
    F: Fn(&[Tensor]) -> rivet_core::Result<O>,
    O: DiffValue,
{
    Ok(Jit {
        f,
        cache: JitCache::default(),
    })
}

impl XlaClient {
    pub fn jit<F, O>(&self, f: F) -> Jit<F>
    where
        F: Fn(&[Tensor]) -> rivet_core::Result<O>,
        O: DiffValue,
    {
        Jit {
            f,
            cache: JitCache::new(self.clone()),
        }
    }
}

impl<F> Jit<F> {
    pub fn call<O: DiffValue>(&self, inputs: &[Tensor]) -> rivet_core::Result<O>
    where
        F: Fn(&[Tensor]) -> rivet_core::Result<O>,
    {
        let (ys, ()) = self
            .cache
            .run(inputs, |xs| Ok(((self.f)(xs)?.tensors(), ())))
            .map_err(|err| match err {
                Error::Tensor(e) => e,
                e => rivet_core::Error::Ir(e.to_string()),
            })?;
        O::from_tensors(ys)
    }
    /// Trace with the physical device specs and keep the flat outputs on PJRT.
    pub fn run_buffers<O: DiffValue>(&self, inputs: &[XlaBuffer]) -> Result<Vec<XlaBuffer>>
    where
        F: Fn(&[Tensor]) -> rivet_core::Result<O>,
    {
        let (ys, ()) = self
            .cache
            .run_buffers(inputs, |xs| Ok(((self.f)(xs)?.tensors(), ())))?;
        Ok(ys)
    }
    pub fn run_buffers_donating<O: DiffValue>(
        &self,
        inputs: &mut [XlaBuffer],
        donate_argnums: &[usize],
    ) -> Result<Vec<XlaBuffer>>
    where
        F: Fn(&[Tensor]) -> rivet_core::Result<O>,
    {
        let (ys, ()) = self
            .cache
            .run_buffers_donating(inputs, donate_argnums, |xs| {
                Ok(((self.f)(xs)?.tensors(), ()))
            })?;
        Ok(ys)
    }
    pub fn cache_info(&self) -> CacheInfo {
        self.cache.cache_info()
    }
    pub fn clear_cache(&self) {
        self.cache.clear_cache()
    }
}
