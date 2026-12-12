//! Reverse traversal borrows immutable nodes. Every invocation owns its
//! cotangents, including when several callers share a graph or a pullback.
use super::graph::{Node, NodeKind};
use super::{AutogradError, AutogradErrorKind, Output, rules};
use crate::{Error, Result, Tensor, TensorId};
use std::collections::{HashMap, hash_map::Entry};
use std::sync::Mutex;

fn seed_for(output: &Output, seed: Option<&Tensor>, op: &'static str) -> Result<Tensor> {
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
    if seed
        .history()
        .is_some_and(|node| node.layer.id != 0 && node.layer.id != output.parent)
    {
        return Err(super::higher_order(op, seed.dtype()));
    }
    // Identity and add may pass this exact handle through to a leaf slot.
    Ok(if seed.history().is_some_and(|n| n.layer.id == 0) {
        seed.detach()
    } else {
        seed.clone()
    })
}

/// A single postorder over all roots visits shared nodes once. Sorted target
/// ids may designate intermediate operations as well as leaves.
/// Postorder ensures every parent has a final reachability flag when its
/// child is visited. The DFS stack can hold multiple edges to the same parent.
fn plan<'a>(
    roots: impl Iterator<Item = &'a Node>,
    targets: Option<&[TensorId]>,
) -> (Vec<&'a Node>, HashMap<TensorId, bool>) {
    debug_assert!(targets.is_none_or(|ids| ids.is_sorted()));
    let mut order = Vec::new();
    let mut needed = HashMap::new();
    let mut stack: Vec<_> = roots.map(|root| (root, false)).collect();
    while let Some((node, expanded)) = stack.pop() {
        if !expanded {
            let Entry::Vacant(entry) = needed.entry(node.id) else {
                continue;
            };
            entry.insert(false);
            if let NodeKind::Op { inputs, .. } = &node.kind {
                stack.push((node, true));
                for parent in inputs.iter().rev().flatten() {
                    stack.push((parent, false));
                }
                continue;
            }
        }
        if targets.is_none()
            || targets.is_some_and(|ids| ids.binary_search(&node.id).is_ok())
            || matches!(&node.kind, NodeKind::Op { inputs, .. }
                if inputs.iter().flatten().any(|parent| needed[&parent.id]))
        {
            needed.insert(node.id, true);
            order.push(node);
        }
    }
    (order, needed)
}

type Update<'a> = (TensorId, &'a Mutex<Option<Tensor>>, Tensor);

fn commit(mut updates: Vec<Update<'_>>) -> Result<()> {
    // Every graph takes the same lock order. Keep all locks through the
    // infallible publication step so a failed lock or add changes no slot.
    updates.sort_unstable_by_key(|(id, _, _)| *id);
    let mut guards = Vec::with_capacity(updates.len());
    for (_, slot, delta) in &mut updates {
        let guard = slot.lock().map_err(|_| {
            Error::Autograd(AutogradError {
                kind: AutogradErrorKind::LockPoisoned,
                op: "backward",
                dtype: delta.dtype(),
                reason: "leaf gradient lock was poisoned".into(),
            })
        })?;
        if let Some(previous) = guard.as_ref() {
            *delta = previous.add(delta)?;
        }
        guards.push(guard);
    }
    for (guard, (_, _, value)) in guards.iter_mut().zip(updates) {
        **guard = Some(value);
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) enum Destination<'a> {
    Slots,
    Leaves,
    Targets(&'a [TensorId]),
    Transform(&'a [TensorId]),
}

fn add(pending: &mut HashMap<TensorId, Tensor>, id: TensorId, contribution: Tensor) -> Result<()> {
    match pending.entry(id) {
        Entry::Vacant(entry) => {
            entry.insert(contribution);
        }
        Entry::Occupied(mut entry) => {
            let total = entry.get().add(&contribution)?;
            entry.insert(total);
        }
    }
    Ok(())
}

/// Validate all roots before traversing edges. The only externally visible
/// writes occur in commit, after all contributions have succeeded.
pub(super) fn run(
    outputs: &[Output],
    seeds: &[Option<&Tensor>],
    destination: Destination<'_>,
    op: &'static str,
) -> Result<HashMap<TensorId, Tensor>> {
    if !seeds.is_empty() && seeds.len() != outputs.len() {
        return Err(Error::InvalidArgument {
            op,
            reason: "expected one seed per output",
        });
    }
    let targets = match destination {
        Destination::Targets(ids) | Destination::Transform(ids) => Some(ids),
        _ => None,
    };
    let mut pending = HashMap::with_capacity(outputs.len());
    for (i, output) in outputs.iter().enumerate() {
        if output.root.is_none() && !matches!(destination, Destination::Transform(_)) {
            return Err(Error::Autograd(AutogradError {
                kind: AutogradErrorKind::NoGraph,
                op,
                dtype: output.dtype,
                reason: format!(
                    "output {i} with shape {:?} has no gradient history",
                    output.shape.dims()
                )
                .into(),
            }));
        }
        let initial = seed_for(output, seeds.get(i).copied().flatten(), op)?;
        if let Some(root) = &output.root {
            add(&mut pending, root.id, initial)?;
        }
    }
    let roots = outputs.iter().rev().filter_map(|o| o.root.as_deref());
    let (order, needed) = plan(roots, targets);
    pending.retain(|id, _| needed[id]);
    let mut updates = Vec::new();
    for node in order.into_iter().rev() {
        if !matches!(destination, Destination::Slots) && matches!(node.kind, NodeKind::Leaf { .. })
        {
            continue;
        }
        let grad = pending
            .remove(&node.id)
            .expect("planned node has an incoming gradient");
        match &node.kind {
            NodeKind::Leaf { slot: Some(slot) } => updates.push((node.id, slot, grad)),
            NodeKind::Leaf { slot: None } => return Err(super::higher_order(op, grad.dtype())),
            NodeKind::Op { inputs, rule } => {
                for (position, parent) in inputs.iter().enumerate() {
                    let Some(parent) = parent else { continue };
                    if needed[&parent.id] {
                        let contribution = rules::apply(node, rule, position, &grad)?;
                        add(&mut pending, parent.id, contribution)?;
                    }
                }
                // All downstream paths have now contributed. Retain the
                // finalized value after propagating through the operation.
                if let Destination::Targets(ids) = destination
                    && ids.binary_search(&node.id).is_ok()
                {
                    pending.insert(node.id, grad);
                }
            }
        }
    }
    if !updates.is_empty() {
        commit(updates)?;
    }
    Ok(pending)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn commit_failure_keeps_all_old_slots() -> Result<()> {
        let x = Tensor::full(2f32, (), &Device::Cpu)?;
        let y = Tensor::full(3f32, (), &Device::Cpu)?;
        let first = Mutex::new(Some(x.clone()));
        let second = Mutex::new(Some(y.clone()));
        let invalid = Tensor::full(1f32, 2, &Device::Cpu)?;
        let updates = vec![(y.id(), &second, invalid), (x.id(), &first, x.clone())];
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
        let updates = vec![(x.id(), &first, x.clone()), (y.id(), &second, y.clone())];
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
        let root = output.root.as_deref().expect("tracked output");
        let (order, needed) = plan(std::iter::once(root), Some(&[x.id()]));
        assert_eq!(order.len(), 4); // x, x², x²*y², x²*y²+x²
        assert!(!needed[&right.id()] && !needed[&y.id()]);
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
        let (order, _) = plan(
            roots.iter().filter_map(|o| o.root.as_deref()),
            Some(&[x.id(), z.id()]),
        );
        assert_eq!(order.len(), 4);
        assert_eq!(order[0].id, x.id());
        assert_eq!(order[1].id, z.id());
        assert_eq!(order.iter().filter(|n| n.id == z.id()).count(), 1);
        Ok(())
    }
}
