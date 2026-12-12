//! Reverse traversal borrows immutable nodes. Every invocation owns its
//! cotangents, including when several callers share a graph or a pullback.
use super::graph::{Node, NodeKind};
use super::{AutogradError, AutogradErrorKind, Output, rules};
use crate::{Error, Result, Tensor, TensorId};
use std::collections::HashMap;
use std::ops::Deref;
pub(super) mod parallel;
pub(super) mod plan;
mod workspace;
pub(super) use plan::PlanCache;
use plan::{BackwardPlan, SKIP};
use std::sync::{Arc, Mutex};

// One-shot recorded plans borrow the owning edge, so a saved output
// can recover its original history without putting a cycle in the tape.
struct Recorded<'a>(&'a Arc<Node>);
impl Deref for Recorded<'_> {
    type Target = Node;
    fn deref(&self) -> &Node {
        self.0
    }
}

pub(super) trait PlannedNode: Deref<Target = Node> + Sync {
    const RECORD: bool = false;
    fn original(&self) -> Option<&Arc<Node>> {
        None
    }
}
impl PlannedNode for &Node {}
impl PlannedNode for Arc<Node> {}
impl PlannedNode for Recorded<'_> {
    const RECORD: bool = true;
    fn original(&self) -> Option<&Arc<Node>> {
        Some(self.0)
    }
}

fn seed_for(
    output: &Output,
    seed: Option<&Tensor>,
    op: &'static str,
    record: bool,
) -> Result<Tensor> {
    let mismatch = |reason: String| {
        Error::Autograd(AutogradError {
            kind: AutogradErrorKind::SeedMismatch,
            op,
            dtype: output.dtype,
            reason: reason.into(),
        })
    };
    let Some(seed) = seed else {
        if output.shape.rank() != 0 {
            return Err(mismatch(format!(
                "output shape {:?} requires an explicit seed",
                output.shape.dims()
            )));
        }
        return Tensor::ones((), output.dtype, &output.device);
    };
    if seed.shape() != &output.shape
        || seed.dtype() != output.dtype
        || !seed.device().same_device(&output.device)
    {
        return Err(mismatch(format!(
            "expected seed with shape {:?}, dtype {} on {:?}, got shape {:?}, dtype {} on {:?}",
            output.shape.dims(),
            output.dtype.name(),
            output.device,
            seed.dims(),
            seed.dtype().name(),
            seed.device(),
        )));
    }
    // Ordinary leaf seeds are constants. A temporary from an unrelated
    // transform would silently lose its history if treated the same way.
    if seed.history().is_some_and(|node| {
        !node.layer.id.is_eager() && !crate::autograd::mode::active().contains(&node.layer)
    }) {
        return Err(super::higher_order(op, seed.dtype()));
    }
    // Identity and add may pass this exact handle through to a leaf slot.
    Ok(
        if !record && seed.history().is_some_and(|n| n.layer.id.is_eager()) {
            seed.detach()
        } else {
            seed.clone()
        },
    )
}

type Update<'a> = (&'a Node, &'a Mutex<Option<Tensor>>, Tensor);

fn commit(mut updates: Vec<Update<'_>>) -> Result<()> {
    // Every graph takes the same lock order. Keep all locks through the
    // infallible publication step so a failed lock or add changes no slot.
    updates.sort_unstable_by_key(|(node, _, _)| node.id);
    let mut guards = Vec::with_capacity(updates.len());
    for (node, slot, delta) in updates {
        let guard = slot.lock().map_err(|_| {
            Error::Autograd(AutogradError {
                kind: AutogradErrorKind::LockPoisoned,
                op: "backward",
                dtype: delta.dtype(),
                reason: "leaf gradient lock was poisoned".into(),
            })
        })?;
        let next = match guard.as_ref() {
            Some(previous) => {
                let merged = super::accumulation::add_delta(previous, delta)?;
                node.check(&merged, "persistent accumulation")?;
                merged
            }
            None => delta,
        };
        guards.push((guard, Some(next)));
    }
    for (guard, value) in &mut guards {
        std::mem::swap(&mut **guard, value);
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) enum Destination<'a> {
    Slots { retain: bool },
    Leaves,
    Targets(&'a [TensorId]),
    Recorded(&'a [TensorId]),
    Transform(&'a [TensorId]),
}

fn add(slot: &mut Option<Tensor>, contribution: Tensor) -> Result<()> {
    *slot = Some(match slot.take() {
        None => contribution,
        Some(previous) => super::accumulation::add_owned(previous, contribution)?,
    });
    Ok(())
}

pub(super) fn run(
    outputs: &[Output],
    seeds: &[Option<&Tensor>],
    destination: Destination<'_>,
    op: &'static str,
    cache: Option<&PlanCache>,
) -> Result<HashMap<TensorId, Tensor>> {
    if !seeds.is_empty() && seeds.len() != outputs.len() {
        return Err(Error::InvalidArgument {
            op,
            reason: "expected one seed per output",
        });
    }
    if !matches!(destination, Destination::Transform(_)) {
        for (i, o) in outputs.iter().enumerate() {
            if o.root.is_none() {
                return Err(Error::Autograd(AutogradError {
                    kind: AutogradErrorKind::NoGraph,
                    op,
                    dtype: o.dtype,
                    reason: format!(
                        "output {i} with shape {:?} has no gradient history",
                        o.shape.dims()
                    )
                    .into(),
                }));
            }
        }
    }
    // A single primitive with only direct edges to one temporary leaf
    // already encodes its entire execution order. Building a second plan
    // for this common case would cost more than the traversal.
    if let Destination::Transform([target]) = destination
        && let [output] = outputs
        && let Some(root) = output.root.as_deref()
        && let NodeKind::Op { inputs, rule } = &root.kind
        && !super::debug::enabled()
        && root.extras.get().is_none()
        && rule.custom().is_none()
        && rule.compiled().is_none()
        && inputs.len() <= 3
        && inputs
            .iter()
            .flatten()
            .all(|n| n.id == *target && n.extras.get().is_none())
    {
        let seed = seed_for(output, seeds.first().copied().flatten(), op, false)?;
        let mut result = None;
        for (position, edge) in inputs.iter().enumerate() {
            if edge.is_some() {
                add(&mut result, rules::apply(root, rule, position, &seed)?)?;
            }
        }
        return Ok(result.into_iter().map(|value| (*target, value)).collect());
    }
    let seed_at = |i: usize| seeds.get(i).copied().flatten();
    if matches!(destination, Destination::Recorded(_)) {
        let plan = plan::build(outputs, destination, Recorded);
        traverse(&plan, outputs, seed_at, op, false)
    } else if let Some(cache) = cache {
        traverse(cache.get(outputs, destination), outputs, seed_at, op, false)
    } else {
        let plan = plan::build(outputs, destination, |node| node.as_ref());
        traverse(
            &plan,
            outputs,
            seed_at,
            op,
            matches!(destination, Destination::Slots { .. }),
        )
    }
}

pub(super) fn traverse<'a, N: PlannedNode>(
    plan: &BackwardPlan<N>,
    outputs: &[Output],
    seed_at: impl Fn(usize) -> Option<&'a Tensor>,
    op: &'static str,
    persistent: bool,
) -> Result<HashMap<TensorId, Tensor>> {
    workspace::with_slots(plan.steps.len(), |slots| {
        // Validate even disconnected outputs, then merge repeated roots.
        for (i, (&slot, output)) in plan.roots.iter().zip(outputs).enumerate() {
            let initial = seed_for(output, seed_at(i), op, N::RECORD)?;
            if slot != SKIP {
                add(&mut slots[slot], initial)?;
                plan.steps[slot]
                    .node
                    .check(slots[slot].as_ref().expect("initialized root slot"), "seed")?;
            }
        }
        if let Some(pool) = parallel::current() {
            return pool.run(plan, slots, op, persistent);
        }
        let mut results = HashMap::new();
        let mut updates = Vec::new();
        // Edges are packed in postorder. Consume them from the end
        // with their owning operation, avoiding an offset per node.
        let mut remaining = plan.parents.as_slice();
        for (slot, step) in plan.steps.iter().enumerate().rev() {
            let node = &*step.node;
            let grad = slots[slot]
                .take()
                .expect("planned node has an incoming gradient");
            let grad = node.run_hooks(grad, N::RECORD)?;
            match &node.kind {
                NodeKind::Leaf { .. } if step.requested => {}
                NodeKind::Leaf { slot: Some(slot) } => {
                    updates.push((node, slot, grad));
                    continue;
                }
                NodeKind::Leaf { slot: None } => return Err(super::higher_order(op, grad.dtype())),
                NodeKind::Op { inputs, rule } => {
                    let (rest, edges) = remaining.split_at(remaining.len() - inputs.len());
                    remaining = rest;
                    propagate(&step.node, rule, edges, &grad, |parent, delta| {
                        let accumulated = slots[parent].is_some();
                        add(&mut slots[parent], delta)?;
                        if accumulated {
                            node.check(
                                slots[parent].as_ref().expect("accumulated gradient"),
                                "accumulation",
                            )?;
                        }
                        Ok(())
                    })?;
                    if persistent && let Some(retained) = node.retained() {
                        updates.push((node, retained, grad));
                        continue;
                    }
                }
            }
            if step.requested {
                results.insert(node.id, grad);
            }
        }
        debug_assert!(remaining.is_empty());
        if !updates.is_empty() {
            commit(updates)?;
        }
        Ok(results)
    })
}

fn propagate(
    node: &impl PlannedNode,
    rule: &super::VjpRule,
    edges: &[usize],
    grad: &Tensor,
    mut emit: impl FnMut(usize, Tensor) -> Result<()>,
) -> Result<()> {
    if !edges.iter().any(|&p| p != SKIP) {
        return Ok(());
    }
    let _projection = node.original().map(super::query::project);
    if node.original().is_some()
        && let Some(custom) = rule.custom()
        && custom.needs_primals()
    {
        return Err(super::query::unsupported(custom.op_name(), grad.dtype()));
    }
    let mut joint = if let Some(r) = rule.compiled() {
        Some(r.apply(node, grad)?.into_iter())
    } else {
        rule.custom()
            .map(|r| r.apply(grad))
            .transpose()?
            .map(Vec::into_iter)
    };
    for (position, &parent) in edges.iter().enumerate() {
        let supplied = joint.as_mut().and_then(Iterator::next);
        if parent != SKIP {
            let delta = match supplied {
                Some(value) => value,
                None => rules::apply(node, rule, position, grad)?,
            };
            node.check(&delta, "pullback")?;
            emit(parent, delta)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn commit_failure_keeps_all_old_slots() -> Result<()> {
        let x = Tensor::full(2f32, (), &Device::Cpu)?;
        let y = Tensor::full(3f32, (), &Device::Cpu)?;
        let a = Node::new(x.id(), NodeKind::Leaf { slot: None });
        let b = Node::new(y.id(), NodeKind::Leaf { slot: None });
        let first = Mutex::new(Some(x.clone()));
        let second = Mutex::new(Some(y.clone()));
        let invalid = Tensor::full(1f32, 2, &Device::Cpu)?;
        let updates = vec![(&b, &second, invalid), (&a, &first, x.clone())];
        assert!(matches!(
            commit(updates),
            Err(Error::ShapeMismatchBinary { .. })
        ));
        assert_eq!(
            first.lock().expect("lock").as_ref().expect("old x").id(),
            x.id()
        );
        assert_eq!(
            second.lock().expect("lock").as_ref().expect("old y").id(),
            y.id()
        );

        let _ = std::panic::catch_unwind(|| {
            let _guard = second.lock().expect("lock");
            panic!("interrupted update");
        });
        let updates = vec![(&a, &first, x.clone()), (&b, &second, y.clone())];
        assert!(matches!(
            commit(updates),
            Err(Error::Autograd(AutogradError {
                kind: AutogradErrorKind::LockPoisoned,
                ..
            }))
        ));
        assert_eq!(
            first.lock().expect("lock").as_ref().expect("old x").id(),
            x.id()
        );
        Ok(())
    }

    #[test]
    fn target_pruning_excludes_other_branches_and_deduplicates_edges() -> Result<()> {
        let x = Tensor::full(1f32, (), &Device::Cpu)?.require_grad()?;
        let y = Tensor::full(2f32, (), &Device::Cpu)?.require_grad()?;
        let left = x.square()?;
        let right = y.square()?;
        let out = left.mul(&right)?.add(&left)?;
        let output = Output::new(&out);
        let plan = plan::build(&[output], Destination::Transform(&[x.id()]), |n| n.clone());
        let order = plan.steps.iter().map(|s| &s.node).collect::<Vec<_>>();
        assert_eq!(order.len(), 4); // x, x², x²*y², x²*y²+x²
        assert!(order.iter().all(|n| n.id != right.id() && n.id != y.id()));
        assert_eq!(order.first().expect("x").id, x.id());
        assert_eq!(order.last().expect("root").id, out.id());
        Ok(())
    }
    #[test]
    fn repeated_roots_visit_their_shared_ancestor_once() -> Result<()> {
        let x = Tensor::full(2f64, (), &Device::Cpu)?.require_grad()?;
        let z = x.square()?;
        let a = z.sin()?;
        let b = z.exp()?;
        let roots = [&z, &a, &b, &z, &a].map(Output::new);
        let plan = plan::build(&roots, Destination::Targets(&[x.id(), z.id()]), |n| {
            n.as_ref()
        });
        let order = plan.steps.iter().map(|s| s.node).collect::<Vec<_>>();
        assert_eq!(order.len(), 4);
        assert_eq!(order[0].id, x.id());
        assert_eq!(order[1].id, z.id());
        assert_eq!(order.iter().filter(|n| n.id == z.id()).count(), 1);
        Ok(())
    }
}
