//! Context-local cache for the eager PTX module and its entry points.

use super::cuda_error;
use crate::Result;
use cuda_core::{Context, Function, Module};
use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

#[derive(Debug, Default)]
struct EagerModule {
    module: Option<Arc<Module>>,
    // The suffix selects the dtype. Borrow the operation name on cache hits.
    functions: HashMap<&'static str, HashMap<String, Function>>,
}

impl EagerModule {
    fn function(&self, name: &str, suffix: &'static str) -> Option<Function> {
        self.functions.get(suffix)?.get(name).cloned()
    }
}

#[derive(Debug, Default)]
pub(super) struct ModuleCache {
    eager: RwLock<EagerModule>,
}

impl ModuleCache {
    pub(super) fn get_or_load_func(
        &self,
        context: &Arc<Context>,
        name: &str,
        suffix: &'static str,
    ) -> Result<Function> {
        if let Some(function) = self
            .eager
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .function(name, suffix)
        {
            return Ok(function);
        }

        let mut cache = self
            .eager
            .write()
            .unwrap_or_else(|error| error.into_inner());
        // Another stream may have filled the entry while we waited for the write lock.
        if let Some(function) = cache.function(name, suffix) {
            return Ok(function);
        }
        let module = if let Some(module) = &cache.module {
            module
        } else {
            let module = context
                .load_module_from_ptx_src(rivet_kernels::EAGER_PTX)
                .map_err(cuda_error)?;
            cache.module.insert(module)
        };
        let function = module
            .load_function(&format!("{name}_{suffix}"))
            .map_err(cuda_error)?;
        cache
            .functions
            .entry(suffix)
            .or_default()
            .insert(name.to_owned(), function.clone());
        Ok(function)
    }

    #[cfg(test)]
    pub(super) fn loaded_module(&self) -> Option<Arc<Module>> {
        self.eager.read().expect("eager cache").module.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaDevice;
    use std::{sync::Barrier, thread};

    #[test]
    fn concurrent_lookup_reuses_one_module_and_function() -> Result<()> {
        let device = CudaDevice::new(0)?;
        let cache = ModuleCache::default();
        let barrier = Barrier::new(4);
        let functions = thread::scope(|scope| {
            (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        cache.get_or_load_func(device.context(), "ones", "f32")
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|worker| worker.join().expect("CUDA lookup thread"))
                .collect::<Result<Vec<_>>>()
        })?;
        assert!(
            functions
                .iter()
                // SAFETY: every Function remains live and the handles are only compared.
                .all(|f| unsafe { f.cu_function() == functions[0].cu_function() })
        );
        assert!(cache.loaded_module().is_some());
        let state = cache.eager.read().expect("eager cache");
        assert_eq!(state.functions["f32"].len(), 1);
        Ok(())
    }
}
