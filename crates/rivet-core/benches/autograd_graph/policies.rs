//! Storage-only experiments. Simulate same-sized node bodies, without
//! graph edges or math. Compare sparse retention and remote destruction.
use super::{ALLOCS, COUNTING, LIVE, PEAK, Relaxed};
use std::{hint::black_box, sync::Arc, time::Instant};

const BYTES: usize = rivet_core::bench::GRAPH_METADATA_BYTES[0];
const BLOCK: usize = 64;
const N: usize = BLOCK * 1024;

fn trial<T: Send + 'static>(name: &str, build: impl Fn() -> Vec<T>) {
    ALLOCS.store(0, Relaxed);
    LIVE.store(0, Relaxed);
    PEAK.store(0, Relaxed);
    COUNTING.store(true, Relaxed);
    let mut items = build();
    let allocations = ALLOCS.load(Relaxed);
    let held = LIVE.load(Relaxed);
    // Keep one handle from each group. Release spare handle capacity too.
    let mut i = 0usize;
    items.retain(|_| {
        let keep = i.is_multiple_of(BLOCK);
        i += 1;
        keep
    });
    items.shrink_to_fit();
    let sparse = LIVE.load(Relaxed);
    drop(items);
    COUNTING.store(false, Relaxed);
    assert_eq!(LIVE.load(Relaxed), 0);

    let mut local = [0u128; 7];
    let mut remote = [0u128; 7];
    for (a, b) in local.iter_mut().zip(&mut remote) {
        let items = black_box(build());
        let start = Instant::now();
        drop(items);
        *a = start.elapsed().as_nanos();
        let items = black_box(build());
        *b = std::thread::spawn(move || {
            let start = Instant::now();
            drop(items);
            start.elapsed().as_nanos()
        })
        .join()
        .unwrap();
    }
    local.sort_unstable();
    remote.sort_unstable();
    println!(
        "{name} handles={N} alloc={allocations} live_B={held} sparse_B={sparse} drop_us={} remote_drop_us={}",
        local[3] / 1000,
        remote[3] / 1000
    );
}

pub(super) fn run() {
    let nodes = || {
        (0..N)
            .map(|i| Arc::new([i as u8; BYTES]))
            .collect::<Vec<_>>()
    };
    trial("individual", nodes);
    trial("blocks64", || {
        let mut items = Vec::with_capacity(N);
        for i in 0..N / BLOCK {
            let block = Arc::new([[i as u8; BYTES]; BLOCK]);
            items.extend((0..BLOCK).map(|index| (block.clone(), index)));
        }
        items
    });
    // Optimistic upper bound: all slots have a unique owner and return
    // to the same thread. A long-lived pool holds N slots while idle.
    let mut pool = nodes();
    let mut fresh = [0u128; 7];
    let mut recycle = [0u128; 7];
    for (f, r) in fresh.iter_mut().zip(&mut recycle) {
        let start = Instant::now();
        drop(black_box(nodes()));
        *f = start.elapsed().as_nanos();
        let start = Instant::now();
        let mut batch = Vec::with_capacity(N);
        for i in 0..N {
            let mut slot = pool.pop().unwrap();
            *Arc::get_mut(&mut slot).unwrap() = [i as u8; BYTES];
            batch.push(slot);
        }
        pool.append(black_box(&mut batch));
        drop(batch);
        *r = start.elapsed().as_nanos();
    }
    fresh.sort_unstable();
    recycle.sort_unstable();
    println!(
        "pool handles={N} fresh_us={} recycle_us={}",
        fresh[3] / 1000,
        recycle[3] / 1000
    );
    println!(
        "product_inline_lower_bound_B={}",
        size_of::<(
            Option<(rivet_core::Layout, Arc<rivet_core::Storage>)>,
            Option<(rivet_core::Layout, Arc<rivet_core::Storage>)>
        )>()
    );
}
