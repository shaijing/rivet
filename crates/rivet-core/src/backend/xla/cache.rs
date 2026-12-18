//! Bounded process-local caches. Never hold the LRU mutex over a user
//! callback, compilation, execution or wait for another thread.

use once_cell::sync::OnceCell;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

const CAPACITY: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheInfo {
    pub hits: usize,
    pub misses: usize,
    pub size: usize,
    pub capacity: usize,
}

type Entry<V> = Arc<OnceCell<Arc<V>>>;

struct State<K, V> {
    entries: VecDeque<(K, Entry<V>)>,
    hits: usize,
    misses: usize,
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
        }
    }

    pub fn clear(&self) {
        let old = {
            let mut state = self.0.lock().expect("poisoned XLA cache");
            state.hits = 0;
            state.misses = 0;
            std::mem::take(&mut state.entries)
        };
        drop(old);
    }

    pub fn get<E>(&self, key: &K, build: impl FnOnce() -> Result<V, E>) -> Result<Arc<V>, E> {
        let (cell, evicted) = {
            let mut state = self.0.lock().expect("poisoned XLA cache");
            let entry = if let Some(i) = state.entries.iter().position(|(k, _)| k == key) {
                state.hits += 1;
                state.entries.remove(i).expect("matched cache entry")
            } else {
                state.misses += 1;
                (key.clone(), Arc::new(OnceCell::new()))
            };
            let cell = entry.1.clone();
            state.entries.push_front(entry);
            let evicted = if state.entries.len() > CAPACITY {
                state.entries.pop_back()
            } else {
                None
            };
            (cell, evicted)
        };
        drop(evicted);
        let value = cell.get_or_try_init(|| build().map(Arc::new));
        if value.is_err() {
            let mut state = self.0.lock().expect("poisoned XLA cache");
            // A concurrent waiter may already be retrying this key.
            if Arc::strong_count(&cell) == 2 {
                state.entries.retain(|(_, v)| !Arc::ptr_eq(v, &cell));
            }
        }
        value.cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
