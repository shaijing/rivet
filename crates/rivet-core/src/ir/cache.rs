//! One reusable native specialization per shape, dtype, device and static key.
use super::{CompiledProgram, Expr, TensorSpec, make_ir};
use crate::{Error, Result, Tensor};
use std::{
    collections::HashMap,
    hash::Hash,
    sync::{Arc, Condvar, Mutex},
    thread::{self, ThreadId},
};

#[derive(Default)]
enum State<T> {
    #[default]
    Vacant,
    Building(ThreadId),
    Ready(T),
}
pub(super) struct Entry<T = CompiledProgram> {
    state: Mutex<State<T>>,
    wait: Condvar,
}
fn poisoned() -> Error {
    Error::Compilation("specialization cache poisoned".into())
}

impl<T> Default for Entry<T> {
    fn default() -> Self {
        Self {
            state: Mutex::new(State::Vacant),
            wait: Condvar::new(),
        }
    }
}
impl<T: Clone> Entry<T> {
    pub(super) fn ready(&self) -> bool {
        self.state
            .lock()
            .is_ok_and(|s| matches!(*s, State::Ready(_)))
    }
    pub(super) fn lower(&self, build: impl FnOnce() -> Result<T>) -> Result<T> {
        let mut guard = self.state.lock().map_err(|_| poisoned())?;
        loop {
            match &*guard {
                State::Ready(compiled) => return Ok(compiled.clone()),
                State::Building(owner) if *owner == thread::current().id() => {
                    return Err(Error::Compilation(
                        "recursive compilation of the same signature".into(),
                    ));
                }
                State::Building(_) => guard = self.wait.wait(guard).map_err(|_| poisoned())?,
                State::Vacant => break,
            }
        }
        *guard = State::Building(thread::current().id());
        drop(guard);
        // Clear the in-flight marker on errors and unwind. No user code
        // executes with either the cache or this entry locked.
        let _reset = std::mem::DropGuard::new((), |_| {
            if let Ok(mut state) = self.state.lock()
                && matches!(*state, State::Building(_))
            {
                *state = State::Vacant;
            }
            self.wait.notify_all();
        });
        let result = build()?;
        *self.state.lock().map_err(|_| poisoned())? = State::Ready(result.clone());
        Ok(result)
    }
}

// Runtime stream handles are not part of a specialization key.
type InputKey = (crate::Shape, crate::DType, crate::DeviceLocation);
type Entries<K> = Mutex<HashMap<(Vec<InputKey>, K), Arc<Entry>>>;

/// Static values are immutable keys. Closures should use explicit inputs
/// for all dependencies that change between calls.
pub struct StaticJit<K, F> {
    trace: F,
    entries: Entries<K>,
}

pub fn jit_with_static<K: Clone + Hash + Eq, F>(trace: F) -> StaticJit<K, F>
where
    F: Fn(&[Expr], &K) -> Result<Vec<Expr>>,
{
    StaticJit {
        trace,
        entries: Default::default(),
    }
}

impl<K: Clone + Hash + Eq, F> StaticJit<K, F> {
    fn lookup(&self, specs: &[TensorSpec], key: &K) -> Result<Arc<Entry>> {
        let mut map = self.entries.lock().map_err(|_| poisoned())?;
        Ok(map
            .entry((
                specs
                    .iter()
                    .map(|s| (s.shape.clone(), s.dtype, s.device.location()))
                    .collect(),
                key.clone(),
            ))
            .or_default()
            .clone())
    }
    pub fn lower(&self, specs: &[TensorSpec], key: &K) -> Result<CompiledProgram>
    where
        F: Fn(&[Expr], &K) -> Result<Vec<Expr>>,
    {
        self.lookup(specs, key)?
            .lower(|| make_ir(|args| (self.trace)(args, key), specs)?.compile())
    }
    pub fn run(&self, inputs: &[Tensor], key: &K) -> Result<Vec<Tensor>>
    where
        F: Fn(&[Expr], &K) -> Result<Vec<Expr>>,
    {
        self.lower(&inputs.iter().map(TensorSpec::of).collect::<Vec<_>>(), key)?
            .run(inputs)
    }
    pub fn cache_size(&self) -> usize {
        self.entries
            .lock()
            .expect("cache lock")
            .values()
            .filter(|entry| matches!(*entry.state.lock().expect("entry lock"), State::Ready(_)))
            .count()
    }
    pub fn clear_cache(&self) {
        let old = std::mem::take(&mut *self.entries.lock().expect("cache lock"));
        drop(old);
    }
}

pub struct Jit<F>(StaticJit<(), F>);
pub fn jit<F: Fn(&[Expr]) -> Result<Vec<Expr>>>(trace: F) -> Jit<F> {
    Jit(StaticJit {
        trace,
        entries: Default::default(),
    })
}
impl<F: Fn(&[Expr]) -> Result<Vec<Expr>>> Jit<F> {
    pub fn lower(&self, specs: &[TensorSpec]) -> Result<CompiledProgram> {
        self.0
            .lookup(specs, &())?
            .lower(|| make_ir(&self.0.trace, specs)?.compile())
    }
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.lower(&inputs.iter().map(TensorSpec::of).collect::<Vec<_>>())?
            .run(inputs)
    }
    pub fn cache_size(&self) -> usize {
        self.0.cache_size()
    }
    pub fn clear_cache(&self) {
        self.0.clear_cache()
    }
}
