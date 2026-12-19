//! Bounded process-local caches. Never hold the LRU mutex over a user
//! callback, compilation, execution or wait for another thread.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use once_cell::sync::OnceCell;

const CAPACITY: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheInfo {
    pub hits: usize,
    pub misses: usize,
    pub size: usize,
    pub capacity: usize,
    /// Successfully built entries. Counts traces for a plan cache.
    pub compilations: usize,
    /// Reason for the most recent miss, compared with the MRU entry.
    pub last_miss: Option<&'static str>,
}

type Entry<V> = Arc<OnceCell<Arc<V>>>;

struct State<K, V> {
    entries: VecDeque<(K, Entry<V>)>,
    hits: usize,
    misses: usize,
    compilations: usize,
    last_miss: Option<&'static str>,
}

pub struct Cache<K, V>(Mutex<State<K, V>>);

impl<K: Eq + Clone, V> Default for Cache<K, V> {
    fn default() -> Self {
        Self::new()
    }
}
impl<K: Eq + Clone, V> Cache<K, V> {
    pub fn new() -> Self {
        Self(Mutex::new(State {
            entries: VecDeque::new(),
            hits: 0,
            misses: 0,
            compilations: 0,
            last_miss: None,
        }))
    }

    pub fn info(&self) -> CacheInfo {
        let state = self.0.lock().expect("poisoned XLA cache");
        CacheInfo {
            hits: state.hits,
            misses: state.misses,
            size: state
                .entries
                .iter()
                .filter(|(_, v)| v.get().is_some())
                .count(),
            capacity: CAPACITY,
            compilations: state.compilations,
            last_miss: state.last_miss,
        }
    }

    pub fn clear(&self) {
        let old = {
            let mut state = self.0.lock().expect("poisoned XLA cache");
            state.hits = 0;
            state.misses = 0;
            state.compilations = 0;
            state.last_miss = None;
            std::mem::take(&mut state.entries)
        };
        drop(old);
    }

    pub fn get<E>(&self, key: &K, build: impl FnOnce() -> Result<V, E>) -> Result<Arc<V>, E> {
        self.get_by(|k| k == key, || key.clone(), build)
    }

    pub fn get_with_reason<E>(
        &self,
        key: &K,
        reason: &'static str,
        build: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E> {
        self.get_by_reason(|k| k == key, || key.clone(), |_| reason, build)
    }

    // Compare borrowed keys in place and only allocate an owned key on a miss.
    pub(super) fn get_by<E>(
        &self,
        matches: impl Fn(&K) -> bool,
        own: impl FnOnce() -> K,
        build: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E> {
        self.get_by_reason(matches, own, |_| "key", build)
    }

    /// The key functions run under the cache lock. They must be pure and
    /// must never invoke user callbacks. The builder runs outside the lock.
    pub fn get_by_reason<E>(
        &self,
        matches: impl Fn(&K) -> bool,
        own: impl FnOnce() -> K,
        reason: impl FnOnce(Option<&K>) -> &'static str,
        build: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E> {
        let cell = {
            let mut state = self.0.lock().expect("poisoned XLA cache");
            let found = state.entries.iter().position(|(k, _)| matches(k));
            // The most recent ready entry needs neither LRU movement nor
            // another reference to the single-flight cell.
            if found == Some(0)
                && let Some(value) = state.entries[0].1.get().cloned()
            {
                state.hits += 1;
                return Ok(value);
            }
            let entry = if let Some(i) = found {
                state.hits += 1;
                state.entries.remove(i).expect("matched cache entry")
            } else {
                state.misses += 1;
                state.last_miss = Some(if state.entries.is_empty() {
                    "cold"
                } else {
                    reason(state.entries.front().map(|entry| &entry.0))
                });
                (own(), Arc::new(OnceCell::new()))
            };
            let cell = entry.1.clone();
            state.entries.push_front(entry);
            cell
        };
        let mut built = false;
        let value = cell.get_or_try_init(|| {
            built = true;
            build().map(Arc::new)
        });
        if built {
            let mut state = self.0.lock().expect("poisoned XLA cache");
            if value.is_ok() && state.entries.iter().any(|(_, v)| Arc::ptr_eq(v, &cell)) {
                state.compilations += 1;
            }
            // Waiters can retry an error immediately. Never remove a retry
            // that has already succeeded or a replacement after clear().
            if value.is_err() && Arc::strong_count(&cell) == 2 && cell.get().is_none() {
                state.entries.retain(|(_, v)| !Arc::ptr_eq(v, &cell));
            }
            // Only ready entries count against capacity. Evicting pending
            // builds would allow the same specialization to compile twice.
            if state.entries.len() > CAPACITY {
                let victim = state
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, v))| v.get().is_some())
                    .nth(CAPACITY)
                    .map(|(i, _)| i);
                let evicted = victim.and_then(|i| state.entries.remove(i));
                drop(state);
                drop(evicted);
            }
        }
        value.cloned()
    }
}

impl<S: Eq + Clone, V> Cache<Vec<S>, V> {
    /// Look up a flat signature without constructing a temporary vector.
    /// The field accessor must be pure as it runs under the cache lock.
    pub fn get_signature<T, E>(
        &self,
        inputs: &[T],
        spec: fn(&T) -> &S,
        build: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E> {
        self.get_by(
            |key| key.len() == inputs.len() && inputs.iter().map(spec).eq(key),
            || inputs.iter().map(spec).cloned().collect(),
            build,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::xla::cache::*;

    #[test]
    fn borrowed_signatures_preserve_arity_order_and_cache_hits() {
        let cache = Cache::new();
        let lookup = |inputs: &[u32], value| {
            *cache
                .get_signature::<_, ()>(inputs, |x| x, || Ok(value))
                .unwrap()
        };
        assert_eq!(lookup(&[1, 2], 10), 10);
        assert_eq!(lookup(&[1, 2], 20), 10);
        assert_eq!(lookup(&[2, 1], 30), 30);
        assert_eq!(lookup(&[1], 40), 40);
        assert_eq!(lookup(&[1, 2], 50), 10);
        assert_eq!(cache.info().hits, 2);
        assert_eq!(cache.info().misses, 3);
        cache.clear();
        assert_eq!(lookup(&[1, 2], 60), 60);
    }

    #[test]
    fn pending_entry_survives_lru_pressure() {
        let cache = Cache::new();
        let gate = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let pending = scope.spawn(|| {
                cache.get::<()>(&0, || {
                    gate.wait();
                    gate.wait();
                    Ok(0)
                })
            });
            gate.wait();
            for key in 1..=CAPACITY {
                cache.get::<()>(&key, || Ok(key)).expect("build");
            }
            let info = cache.info();
            let retained = cache
                .0
                .lock()
                .expect("cache")
                .entries
                .iter()
                .any(|(k, _)| *k == 0);
            gate.wait();
            pending.join().expect("thread").expect("build");
            assert!(retained);
            assert_eq!(info.size, CAPACITY);
            assert_eq!(cache.info().size, CAPACITY);
        });
    }

    #[test]
    fn failed_build_preserves_ready_entries_and_can_retry() {
        let cache = Cache::new();
        for key in 0..CAPACITY {
            cache.get::<()>(&key, || Ok(key)).expect("build");
        }
        assert!(cache.get(&CAPACITY, || Err(())).is_err());
        assert_eq!(cache.info().size, CAPACITY);
        cache.get::<()>(&CAPACITY, || Ok(CAPACITY)).expect("retry");
        assert_eq!(cache.info().misses, CAPACITY + 2);
    }

    #[test]
    fn least_recently_used_entry_is_evicted() {
        let cache = Cache::new();
        for i in 0..CAPACITY {
            cache
                .get::<()>(&i, || Ok(i))
                .expect("infallible cache lookup");
        }
        let first = cache
            .get::<()>(&0, || panic!("hit"))
            .expect("infallible cache lookup");
        cache
            .get::<()>(&CAPACITY, || Ok(CAPACITY))
            .expect("infallible cache lookup");
        assert_eq!(cache.info().size, CAPACITY);
        assert!(Arc::ptr_eq(
            &first,
            &cache
                .get::<()>(&0, || panic!("hit"))
                .expect("infallible cache lookup")
        ));
        assert_eq!(
            *cache
                .get::<()>(&1, || Ok(100))
                .expect("infallible cache lookup"),
            100
        );
        cache.clear();
        assert_eq!(*first, 0);
        assert_eq!(cache.info().hits, 0);
    }
}
