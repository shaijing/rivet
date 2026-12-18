//! Per-function specialization and composition with outer transforms.
use crate::{CacheInfo, Error, Result, XlaBuffer, XlaClient, XlaExecutable, cache::Cache};
use once_cell::sync::OnceCell;
use rivet_core::{DiffValue, FrozenProgram, Tensor, TensorSpec, ir::trace_jit};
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

/// A single function's signature cache. Bindings can retain output container
/// metadata alongside each plan. Use a separate instance for each callback.
pub struct JitCache<M> {
    client: XlaClient,
    plans: Cache<Vec<TensorSpec>, Specialization<M>>,
}
impl<M: Clone> JitCache<M> {
    pub fn new(client: XlaClient) -> Self {
        Self {
            client,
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
        let specs: Vec<_> = inputs.iter().map(|x| x.spec().clone()).collect();
        let nested = inputs.iter().any(Tensor::is_tracer);
        let entry = self.specialize(specs, nested, trace)?;
        let values = if nested {
            // Rebind the stored primitives so AD or a surrounding trace sees
            // the whole function. PJRT accepts only concrete inputs.
            entry.plan.eval(inputs)?
        } else {
            entry
                .executable
                .get_or_try_init(|| self.client.compile_frozen(&entry.plan))?
                .run(inputs)?
        };
        Ok((values, entry.output.clone()))
    }

    pub fn run_buffers(
        &self,
        inputs: &[XlaBuffer],
        trace: impl FnOnce(&[Tensor]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<(Vec<XlaBuffer>, M)> {
        for (i, x) in inputs.iter().enumerate() {
            if !x.matches(&self.client.target) {
                return Err(Error::BufferInput(i));
            }
        }
        let specs = inputs.iter().map(|x| x.spec().clone()).collect();
        let entry = self.specialize(specs, false, trace)?;
        let values = entry
            .executable
            .get_or_try_init(|| self.client.compile_frozen(&entry.plan))?
            .run_buffers(inputs)?;
        Ok((values, entry.output.clone()))
    }

    fn specialize(
        &self,
        specs: Vec<TensorSpec>,
        nested: bool,
        trace: impl FnOnce(&[Tensor]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<Arc<Specialization<M>>> {
        let id = std::ptr::from_ref(self) as usize;
        if TRACING.with_borrow(|s| s.contains(&id)) {
            return Err(Error::RecursiveJit);
        }
        self.plans.get(&specs, || {
            TRACING.with_borrow_mut(|s| s.push(id));
            let _guard = TraceGuard;
            let mut output = None;
            let plan = trace_jit(
                |xs| {
                    let (ys, meta) = trace(xs)?;
                    output = Some(meta);
                    Ok(ys)
                },
                &specs,
            )?;
            let executable = if nested {
                OnceCell::new()
            } else {
                OnceCell::with_value(self.client.compile_frozen(&plan)?)
            };
            Ok(Specialization {
                plan,
                output: output.expect("successful trace"),
                executable,
            })
        })
    }
}

/// A lazy compiled function. Captures are fixed until the next trace.
pub struct Jit<F> {
    f: F,
    cache: JitCache<()>,
}

/// Lazily compile a pure tensor function with a fresh CPU client.
pub fn jit<F, O>(f: F) -> Result<Jit<F>>
where
    F: Fn(&[Tensor]) -> rivet_core::Result<O>,
    O: DiffValue,
{
    Ok(XlaClient::cpu()?.jit(f))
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
    pub fn cache_info(&self) -> CacheInfo {
        self.cache.cache_info()
    }
    pub fn clear_cache(&self) {
        self.cache.clear_cache()
    }
}
