//! Graph parallelism uses a pool owned by the current scope. Workers never
//! lock gradient slots. The coordinator is the only writer to pending values.
use super::{BackwardPlan, Node, NodeKind, PlannedNode, SKIP, add, commit, propagate};
use crate::autograd::{debug, mode};
use crate::{Error, Result, Tensor, TensorId};
use rayon::prelude::*;
use std::{
    cell::RefCell,
    cmp::Reverse,
    collections::HashMap,
    marker::PhantomData,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelOptions {
    /// Number of worker threads. One uses the ordinary serial traversal.
    pub workers: usize,
    /// Accumulate contributions in serial postorder, independent of completion.
    pub deterministic: bool,
}
impl Default for ParallelOptions {
    fn default() -> Self {
        Self {
            workers: 1,
            deterministic: true,
        }
    }
}

pub(super) struct Pool {
    workers: rayon::ThreadPool,
    deterministic: bool,
}

thread_local! {static ACTIVE:RefCell<Option<Arc<Pool>>> = const {RefCell::new(None)};}

/// A scoped graph scheduler. The guard cannot move between threads.
#[must_use]
pub struct ParallelGuard {
    old: Option<Arc<Pool>>,
    local: PhantomData<Rc<()>>,
}
impl ParallelGuard {
    pub fn new(options: ParallelOptions) -> Result<Self> {
        let invalid = |reason| Error::InvalidArgument {
            op: "parallel_backward",
            reason,
        };
        if options.workers == 0 || options.workers > rayon::max_num_threads() {
            return Err(invalid(
                "worker count must be positive and within the Rayon thread limit",
            ));
        }
        let pool = if options.workers == 1 {
            None
        } else {
            let workers = rayon::ThreadPoolBuilder::new()
                .num_threads(options.workers)
                .thread_name(|i| format!("rivet-backward-{i}"))
                .build()
                .map_err(|_| invalid("could not start reverse worker threads"))?;
            Some(Arc::new(Pool {
                workers,
                deterministic: options.deterministic,
            }))
        };
        Ok(Self {
            old: ACTIVE.replace(pool),
            local: PhantomData,
        })
    }
}
impl Drop for ParallelGuard {
    fn drop(&mut self) {
        ACTIVE.set(self.old.take());
    }
}

/// Schedule independent ready nodes together for all reverse calls in f.
pub fn parallel_backward<R>(options: ParallelOptions, f: impl FnOnce() -> Result<R>) -> Result<R> {
    let _guard = ParallelGuard::new(options)?;
    f()
}

pub(super) fn current() -> Option<Arc<Pool>> {
    ACTIVE.with_borrow(Clone::clone)
}

struct Completed {
    index: usize,
    finish: usize,
    contributions: Vec<(usize, Tensor)>,
    keep: Option<Tensor>,
}

fn evaluate(
    node: &impl PlannedNode,
    index: usize,
    incoming: Tensor,
    edges: &[usize],
    keep: bool,
) -> Result<Completed> {
    let grad = node.run_hooks(incoming, node.original().is_some())?;
    let mut contributions = Vec::new();
    if let NodeKind::Op { rule, .. } = &node.kind {
        contributions.reserve(edges.len());
        propagate(node, rule, edges, &grad, |slot, delta| {
            contributions.push((slot, delta));
            Ok(())
        })?;
    }
    Ok(Completed {
        index,
        finish: 0,
        contributions,
        keep: keep.then_some(grad),
    })
}

impl Pool {
    pub(super) fn run<N: PlannedNode>(
        &self,
        plan: &BackwardPlan<N>,
        slots: &mut [Option<Tensor>],
        op: &'static str,
        persistent: bool,
    ) -> Result<HashMap<TensorId, Tensor>> {
        let count = plan.steps.len();
        let mut waiting = vec![0usize; count];
        let mut starts = Vec::with_capacity(count + 1);
        starts.push(0);
        for step in &plan.steps {
            let arity = match &step.node.kind {
                NodeKind::Leaf { .. } => 0,
                NodeKind::Op { inputs, .. } => inputs.len(),
            };
            starts.push(starts.last().expect("initial offset") + arity);
        }
        for &parent in &plan.parents {
            if parent != SKIP {
                waiting[parent] += 1;
            }
        }
        let mut ready: Vec<usize> = (0..count).rev().filter(|&i| waiting[i] == 0).collect();
        let layer = mode::active();
        let monitor = debug::options();
        let mut deferred: HashMap<usize, Vec<(usize, Tensor)>> = HashMap::new();
        let mut results = HashMap::new();
        let mut updates = Vec::new();
        let mut visited = 0;
        let process = |(index, value): (usize, Tensor)| {
            let step = &plan.steps[index];
            let node = &*step.node;
            if persistent && matches!(node.kind, NodeKind::Leaf { slot: None }) {
                return Err(super::super::higher_order(op, value.dtype()));
            }
            let keep = step.requested || persistent && node.retained().is_some();
            evaluate(
                &step.node,
                index,
                value,
                &plan.parents[starts[index]..starts[index + 1]],
                keep,
            )
        };
        while !ready.is_empty() {
            let mut take =
                |index: usize| (index, slots[index].take().expect("all children completed"));
            let mut completed = if ready.len() == 1 {
                vec![process(take(ready.pop().expect("one ready node")))?]
            } else {
                let jobs = ready.drain(..).map(take).collect::<Vec<_>>();
                let finished = AtomicUsize::new(0);
                // Result collection cancels jobs that have not started. The
                // scope joins all running jobs before propagating an error.
                self.workers.install(|| {
                    jobs.into_par_iter()
                        .map(|(i, g)| {
                            let _layer = mode::enter(layer.clone());
                            let _reverse = mode::reverse(op, g.dtype(), layer.id)?;
                            let _record =
                                mode::GradModeGuard::new(N::RECORD || !layer.id.is_eager());
                            let _monitor = monitor.map(debug::AnomalyGuard::new);
                            let mut item = process((i, g))?;
                            if !self.deterministic {
                                item.finish = finished.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(item)
                        })
                        .collect::<Result<Vec<_>>>()
                })?
            };
            if !self.deterministic {
                completed.sort_unstable_by_key(|w| w.finish);
            }
            visited += completed.len();
            for item in completed {
                let step = &plan.steps[item.index];
                let node = &*step.node;
                if let Some(value) = item.keep {
                    if step.requested {
                        results.insert(node.id, value);
                    } else if let Some(slot) = node.retained() {
                        updates.push((node, slot, value));
                    }
                }
                for (parent, delta) in item.contributions {
                    waiting[parent] -= 1;
                    if self.deterministic
                        && (waiting[parent] != 0 || deferred.contains_key(&parent))
                    {
                        // Preserve the original edge order for duplicate
                        // arguments, even when children are at different depths.
                        deferred
                            .entry(parent)
                            .or_default()
                            .push((item.index, delta));
                        if waiting[parent] == 0 {
                            let mut terms = deferred.remove(&parent).expect("deferred edges");
                            terms.sort_by_key(|(i, _)| Reverse(*i));
                            for (source, term) in terms {
                                merge(&plan.steps[source].node, &mut slots[parent], term)?;
                            }
                        }
                    } else {
                        merge(node, &mut slots[parent], delta)?;
                    }
                    if waiting[parent] == 0 {
                        ready.push(parent);
                    }
                }
            }
        }
        debug_assert_eq!(visited, count);
        if !updates.is_empty() {
            commit(updates)?;
        }
        Ok(results)
    }
}

fn merge(node: &Node, slot: &mut Option<Tensor>, value: Tensor) -> Result<()> {
    let accumulated = slot.is_some();
    add(slot, value)?;
    if accumulated {
        node.check(slot.as_ref().expect("merged value"), "accumulation")?;
    }
    Ok(())
}
