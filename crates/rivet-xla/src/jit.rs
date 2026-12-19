//! Per-function specialization and composition with outer transforms.
use crate::{CacheInfo, Error, Result, XlaBuffer, XlaClient, XlaExecutable, cache::Cache};
use once_cell::sync::OnceCell;
use rivet_core::{
    Device, DiffValue, FrozenProgram, Tensor, TensorSpec, TransformContext, TransformKind,
    ir::trace_jit,
};
use std::{cell::RefCell, sync::Arc};

struct Specialization<M> {
    plan: Arc<FrozenProgram>,
    output: M,
    executable: OnceCell<XlaExecutable>,
    batches: Cache<(usize, Vec<Option<usize>>), BatchExecutable>,
}

struct BatchExecutable {
    executable: XlaExecutable,
    axes: Vec<Option<usize>>,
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
    Automatic(Cache<Device, XlaClient>),
}

impl Clients {
    fn compile(&self, plan: &Arc<FrozenProgram>) -> Result<XlaExecutable> {
        match self {
            Self::Fixed(client) => client.compile_shared(Arc::clone(plan)),
            Self::Automatic(clients) => {
                let location = plan
                    .inputs()
                    .iter()
                    .find(|s| !s.device.is_host_accessible())
                    .map_or(Device::Cpu, |s| s.device);
                let client = clients.get(&location, || match location {
                    Device::Host => Err(Error::DeviceMismatch),
                    Device::Cpu => XlaClient::cpu(),
                    Device::Cuda(i) => XlaClient::cuda(i),
                })?;
                client.compile_shared(Arc::clone(plan))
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
            Clients::Fixed(c) => Some(c.device().to_owned()),
            Clients::Automatic(_) => None,
        };
        let mut nested = false;
        for x in inputs {
            if !x.device().is_host_accessible() {
                let location = x.device().to_owned();
                if *target.get_or_insert(location) != location {
                    return Err(Error::DeviceMismatch);
                }
            }
            nested |= x.is_tracer();
        }
        let entry = self.specialize(inputs, Tensor::spec, nested, || Ok(inputs.to_vec()), trace)?;
        let values = if nested
            && TransformContext::depth() == 1
            && inputs.iter().any(|x| x.batch_dim().is_some())
        {
            self.run_batch(&entry, inputs)?
        } else if nested {
            // Rebind the stored primitives so AD or a surrounding trace sees
            // the whole function. PJRT accepts only concrete inputs.
            entry.plan.eval(inputs)?
        } else {
            entry
                .executable
                .get_or_try_init(|| self.clients.compile(&entry.plan))?
                .run_concrete(inputs)?
        };
        Ok((values, entry.output.clone()))
    }

    // Transform the cached sample program once per size and axis placement.
    // A surrounding JIT or AD trace instead sees the individual primitives.
    fn run_batch(&self, entry: &Specialization<M>, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let axes = inputs.iter().map(Tensor::batch_dim).collect::<Vec<_>>();
        let values = inputs
            .iter()
            .map(|x| x.primal().cloned())
            .collect::<rivet_core::Result<Vec<_>>>()?;
        let size = values
            .iter()
            .zip(&axes)
            .find_map(|(x, a)| a.map(|d| x.dims()[d]))
            .ok_or(rivet_core::Error::NoTransformScope)?;
        let (batch, outputs) = TransformContext::with_parent(|| -> Result<_> {
            let batch = entry.batches.get(&(size, axes.clone()), || -> Result<_> {
                let specs = values.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
                let mut out_axes = Vec::new();
                let plan = trace_jit(
                    |xs| {
                        TransformContext::scope(TransformKind::Vmap, || {
                            let args = xs
                                .iter()
                                .zip(&axes)
                                .map(|(x, a)| match a {
                                    Some(d) => x.as_batch_tracer(*d),
                                    None => Ok(x.clone()),
                                })
                                .collect::<rivet_core::Result<Vec<_>>>()?;
                            let ys = entry.plan.eval(&args)?;
                            out_axes.extend(ys.iter().map(Tensor::batch_dim));
                            ys.iter()
                                .map(|x| x.primal().cloned())
                                .collect::<rivet_core::Result<Vec<_>>>()
                        })
                    },
                    &specs,
                )?;
                Ok(BatchExecutable {
                    executable: self.clients.compile(&Arc::new(plan))?,
                    axes: out_axes,
                })
            })?;
            let outputs = batch.executable.run_concrete(&values)?;
            Ok((batch, outputs))
        })?;
        outputs
            .into_iter()
            .zip(&batch.axes)
            .map(|(x, a)| match a {
                Some(d) => Ok(x.as_batch_tracer(*d)?),
                None => Ok(x),
            })
            .collect()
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
        self.specialize(
            inputs,
            XlaBuffer::spec,
            false,
            || inputs.iter().map(XlaBuffer::to_device_tensor).collect(),
            trace,
        )
    }

    fn specialize<T>(
        &self,
        inputs: &[T],
        spec: fn(&T) -> &TensorSpec,
        nested: bool,
        runtime: impl FnOnce() -> Result<Vec<Tensor>>,
        trace: impl FnOnce(&[Tensor]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<Arc<Specialization<M>>> {
        let id = std::ptr::from_ref(self) as usize;
        if TRACING.with_borrow(|s| s.contains(&id)) {
            return Err(Error::RecursiveJit);
        }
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
            // Concrete PJRT buffers on either platform can specialize
            // data-dependent extents. Nested traces only have abstract values.
            let (plan, dynamic) = if !nested {
                rivet_core::ir::trace_concrete_call(callback, &runtime()?)?
            } else {
                let specs = inputs.iter().map(spec).cloned().collect::<Vec<_>>();
                (trace_jit(callback, &specs)?, false)
            };
            let plan = Arc::new(plan);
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
                    batches: Cache::new(),
                },
                dynamic,
            ))
        };
        enum Uncached<M> {
            Invocation(Arc<Specialization<M>>),
            Failure(Error),
        }
        match self.plans.get_signature(inputs, spec, || match build() {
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
/// CPU inputs default to CPU. Explicit clients pin the target.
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
            .run(inputs, |xs| Ok(((self.f)(xs)?.tensors(), ())))?;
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
