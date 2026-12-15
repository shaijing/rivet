//! Compiler selection and bounded, process-local executable specialization.
//! A fingerprint is diagnostic only. Cache hits compare all semantic fields.
pub(super) mod lowering;
use super::{CompiledProgram, FrozenProgram, cache::Entry};
use crate::{Error, Result};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

#[derive(Clone)]
pub enum BackendTarget {
    Cpu,
    #[cfg(feature = "nvidia-cuda")]
    Cuda(crate::CudaDevice),
}

#[derive(Clone)]
pub enum BackendExecutable {
    Interpreter(FrozenProgram),
    Native(CompiledProgram),
    #[cfg(feature = "nvidia-cuda")]
    Cuda(super::CudaProgram),
}

/// A compiler receives an immutable, self-contained program. Change the
/// version whenever lowering rules or options invalidate earlier binaries.
pub trait CompilerBackend: Send + Sync {
    fn checked_compile(
        &self,
        p: &FrozenProgram,
        target: &BackendTarget,
    ) -> Result<BackendExecutable> {
        self.check(p, target)?;
        self.compile(p, target)
    }
    fn version(&self) -> u64;
    fn check(&self, program: &FrozenProgram, target: &BackendTarget) -> Result<()>;
    fn compile(&self, program: &FrozenProgram, target: &BackendTarget)
    -> Result<BackendExecutable>;
}

enum Builtin {
    Interpreter,
    Native,
    #[cfg(feature = "nvidia-cuda")]
    Cuda,
}
impl CompilerBackend for Builtin {
    // Both built-in lowerings already run their capability checks after
    // legalization. Avoid reconstructing and optimizing the same graph twice.
    fn checked_compile(
        &self,
        p: &FrozenProgram,
        target: &BackendTarget,
    ) -> Result<BackendExecutable> {
        self.compile(p, target)
    }
    fn version(&self) -> u64 {
        1
    }
    fn check(&self, p: &FrozenProgram, target: &BackendTarget) -> Result<()> {
        match (self, target) {
            (Self::Interpreter, BackendTarget::Cpu) => Ok(()),
            (Self::Native, BackendTarget::Cpu) => {
                super::compiled::check(&p.restore()?.inline_remat()?.optimized()?)
            }
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda, BackendTarget::Cuda(_)) => {
                super::cuda::check(&p.restore()?.inline_remat()?.pruned())
            }
            #[allow(unreachable_patterns)]
            _ => Err(mismatch()),
        }
    }
    fn compile(&self, p: &FrozenProgram, target: &BackendTarget) -> Result<BackendExecutable> {
        match (self, target) {
            (Self::Interpreter, BackendTarget::Cpu) => {
                Ok(BackendExecutable::Interpreter(p.clone()))
            }
            (Self::Native, BackendTarget::Cpu) => p.compile().map(BackendExecutable::Native),
            #[cfg(feature = "nvidia-cuda")]
            (Self::Cuda, BackendTarget::Cuda(d)) => p.compile_cuda(d).map(BackendExecutable::Cuda),
            #[allow(unreachable_patterns)]
            _ => Err(mismatch()),
        }
    }
}
fn mismatch() -> Error {
    Error::Compilation("compiler does not support requested target".into())
}

#[derive(Eq)]
struct Definitions(Arc<crate::ir::portable::ExecutionPlan>);

impl PartialEq for Definitions {
    fn eq(&self, other: &Self) -> bool {
        use super::semantic::SemanticKey;
        SemanticKey(&self.0) == SemanticKey(&other.0)
    }
}

#[derive(PartialEq, Eq)]
struct Key {
    compiler: String,
    version: u64,
    stream: Option<(usize, usize)>,
    hash: u64,
    definitions: Definitions,
}
type Slot = Arc<Entry<BackendExecutable>>;

/// A bounded LRU shared by calls to this registry. The stream is part of
/// CUDA executable identity because handles and uploads belong to that stream.
pub struct BackendRegistry {
    compilers: BTreeMap<String, Arc<dyn CompilerBackend>>,
    lowerings: std::collections::HashMap<lowering::LoweringKey, FrozenProgram>,
    capacity: usize,
    entries: Mutex<VecDeque<(Key, Slot)>>,
}
impl Default for BackendRegistry {
    fn default() -> Self {
        Self::new(32)
    }
}
impl BackendRegistry {
    pub fn new(capacity: usize) -> Self {
        let mut compilers: BTreeMap<String, Arc<dyn CompilerBackend>> = BTreeMap::new();
        compilers.insert("interpreter".into(), Arc::new(Builtin::Interpreter));
        compilers.insert("native".into(), Arc::new(Builtin::Native));
        #[cfg(feature = "nvidia-cuda")]
        compilers.insert("cuda".into(), Arc::new(Builtin::Cuda));
        Self {
            compilers,
            lowerings: Default::default(),
            capacity,
            entries: Mutex::default(),
        }
    }
    pub fn register(&mut self, id: &str, backend: Arc<dyn CompilerBackend>) -> Result<()> {
        if id.trim().is_empty() || self.compilers.contains_key(id) {
            return Err(Error::Compilation(format!(
                "invalid or duplicate backend {id:?}"
            )));
        }
        self.compilers.insert(id.into(), backend);
        Ok(())
    }
    pub fn register_alias(&mut self, id: &str, source: &str) -> Result<()> {
        self.register(id, self.get(source)?.clone())
    }
    pub fn names(&self) -> Vec<String> {
        self.compilers.keys().cloned().collect()
    }
    fn get(&self, id: &str) -> Result<&Arc<dyn CompilerBackend>> {
        self.compilers
            .get(id)
            .ok_or_else(|| Error::Compilation(format!("unknown backend {id:?}")))
    }
    /// Report each registered compiler's rejection reason, or None if supported.
    pub fn capabilities(
        &self,
        p: &FrozenProgram,
        target: &BackendTarget,
    ) -> BTreeMap<String, Option<String>> {
        self.compilers
            .iter()
            .map(|(id, c)| (id.clone(), c.check(p, target).err().map(|e| e.to_string())))
            .collect()
    }
    pub fn check(&self, id: &str, p: &FrozenProgram, target: &BackendTarget) -> Result<()> {
        self.get(id)?.check(p, target)
    }
    /// Share a build across concurrent callers. Failed builds can be retried.
    pub fn compile(
        &self,
        id: &str,
        p: &FrozenProgram,
        target: &BackendTarget,
    ) -> Result<BackendExecutable> {
        let compiler = self.get(id)?;
        let stream = match target {
            BackendTarget::Cpu => None,
            #[cfg(feature = "nvidia-cuda")]
            BackendTarget::Cuda(d) => Some((d.ordinal(), Arc::as_ptr(d.stream()).addr())),
        };
        let key = Key {
            compiler: id.into(),
            version: compiler.version(),
            stream,
            hash: p.fingerprint()?,
            definitions: Definitions(p.definitions()?.clone()),
        };
        let slot = {
            let mut entries = self.entries.lock().expect("backend cache lock");
            let slot = entries
                .iter()
                .position(|(k, _)| k == &key)
                .map(|i| entries.remove(i).expect("known entry").1)
                .unwrap_or_default();
            entries.push_back((key, slot.clone()));
            slot
        };
        // Do not hold the directory lock while checking or compiling. In-flight
        // entries are pinned so eviction never splits a concurrent build.
        let _trim = std::mem::DropGuard::new((), |_| {
            let mut entries = self.entries.lock().expect("backend cache lock");
            let mut removed = Vec::new();
            if !slot.ready() && Arc::strong_count(&slot) == 2 {
                entries.retain(|(_, e)| !Arc::ptr_eq(e, &slot));
            }
            while entries.len() > self.capacity {
                let Some(i) = entries.iter().position(|(_, e)| e.ready()) else {
                    break;
                };
                removed.push(entries.remove(i));
            }
            drop(entries);
            drop(removed);
        });
        slot.lower(|| {
            let executable = compiler.checked_compile(p, target)?;
            let (inputs, outputs) = match (&executable, target) {
                (BackendExecutable::Interpreter(q), BackendTarget::Cpu) => {
                    (q.inputs(), q.output_specs())
                }
                (BackendExecutable::Native(q), BackendTarget::Cpu) => {
                    (q.program().inputs(), q.program().output_specs())
                }
                #[cfg(feature = "nvidia-cuda")]
                (BackendExecutable::Cuda(q), BackendTarget::Cuda(d))
                    if Arc::ptr_eq(q.device().stream(), d.stream()) =>
                {
                    (q.program().inputs(), q.program().output_specs())
                }
                #[allow(unreachable_patterns)]
                _ => return Err(mismatch()),
            };
            if p.inputs() != inputs || p.output_specs() != outputs {
                return Err(Error::Compilation(
                    "backend returned an incompatible signature".into(),
                ));
            }
            Ok(executable)
        })
    }
    pub fn cache_size(&self) -> usize {
        self.entries
            .lock()
            .expect("backend cache lock")
            .iter()
            .filter(|(_, e)| e.ready())
            .count()
    }
    pub fn clear_cache(&self) {
        let old = std::mem::take(&mut *self.entries.lock().expect("backend cache lock"));
        drop(old);
    }
}
