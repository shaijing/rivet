//! Postorder assigns graph-local slots. One-shot plans borrow nodes, while
//! reusable pullbacks own the reachable nodes and no gradient values.
use super::{Destination, Node, NodeKind, Output};
use crate::TensorId;
use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Arc, OnceLock};

pub(in crate::autograd) const SKIP: usize = usize::MAX;

pub(in crate::autograd) struct Step<N> {
    pub node: N,
    pub requested: bool,
}

pub(in crate::autograd) struct BackwardPlan<N> {
    pub steps: Vec<Step<N>>,
    // One slot per original input position, preserving constants and aliases.
    pub parents: Vec<usize>,
    pub roots: Vec<usize>,
}

#[derive(Default)]
pub(in crate::autograd) struct PlanCache(OnceLock<Box<BackwardPlan<Arc<Node>>>>);

impl PlanCache {
    pub(in crate::autograd) fn get(
        &self,
        outputs: &[Output],
        destination: Destination<'_>,
    ) -> &BackwardPlan<Arc<Node>> {
        self.0
            .get_or_init(|| Box::new(build(outputs, destination, Arc::clone)))
    }
}

pub(in crate::autograd) fn build<'a, N>(
    outputs: &'a [Output],
    destination: Destination<'_>,
    save: impl Fn(&'a Arc<Node>) -> N,
) -> BackwardPlan<N> {
    let targets = match destination {
        Destination::Recorded(ids) | Destination::Targets(ids) | Destination::Transform(ids) => {
            Some(ids)
        }
        _ => None,
    };
    debug_assert!(targets.is_none_or(|ids| ids.is_sorted()));
    let mut steps = Vec::new();
    let mut parents = Vec::new();
    let mut ids: HashMap<TensorId, usize> = HashMap::new();
    let mut stack = Vec::new();
    for root in outputs.iter().filter_map(|output| output.root.as_ref()) {
        stack.push((root, false));
        while let Some((node, expanded)) = stack.pop() {
            if !expanded {
                let Entry::Vacant(entry) = ids.entry(node.id) else {
                    continue;
                };
                entry.insert(SKIP);
                if let NodeKind::Op { inputs, .. } = &node.kind {
                    stack.push((node, true));
                    stack.extend(inputs.iter().rev().flatten().map(|parent| (parent, false)));
                    continue;
                }
            }
            let start = parents.len();
            let leaf = matches!(node.kind, NodeKind::Leaf { .. });
            let requested = match destination {
                Destination::Slots { .. } => false,
                Destination::Leaves => leaf,
                Destination::Transform(_) if !leaf => false,
                Destination::Recorded(t) | Destination::Targets(t) | Destination::Transform(t) => {
                    t.binary_search(&node.id).is_ok()
                }
            };
            let mut needed = targets.is_none() || requested;
            if let NodeKind::Op { inputs, .. } = &node.kind {
                for parent in inputs.iter() {
                    let slot = parent.as_ref().map_or(SKIP, |p| ids[&p.id]);
                    needed |= slot != SKIP;
                    parents.push(slot);
                }
            }
            if !needed {
                parents.truncate(start);
                continue;
            }
            ids.insert(node.id, steps.len());
            steps.push(Step {
                node: save(node),
                requested,
            });
        }
    }
    let roots = outputs
        .iter()
        .map(|o| o.root.as_ref().map_or(SKIP, |n| ids[&n.id]))
        .collect();
    BackwardPlan {
        steps,
        parents,
        roots,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Result, Tensor};
    #[test]
    fn concurrent_first_use_publishes_one_plan_and_drop_releases_nodes() -> Result<()> {
        let x = Tensor::full(2f64, (), &Device::Cpu)?.require_grad()?;
        let y = x.square()?.sin()?;
        let outputs = [Output::new(&y)];
        let targets = [x.id()];
        let owner = Arc::downgrade(outputs[0].root.as_ref().unwrap());
        let cache = PlanCache::default();
        assert!(cache.0.get().is_none());
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let plan = cache.get(&outputs, Destination::Transform(&targets));
                        assert_eq!(plan.steps.len(), 3);
                        assert_eq!(plan.parents, [0, 0, 1]);
                        plan
                    })
                })
                .collect();
            for job in jobs {
                let plan = job.join().unwrap();
                assert!(std::ptr::eq(plan, cache.0.get().unwrap().as_ref()));
            }
        });
        drop((x, y, outputs));
        assert!(owner.upgrade().is_some());
        drop(cache);
        assert!(owner.upgrade().is_none());
        Ok(())
    }
}
