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
    // Identity and add may pass this exact handle through to a leaf slot.
    Ok(if seed.requires_grad() {
        seed.detach()
    } else {
        seed.clone()
    })
}

/// Postorder ensures every parent has a final reachability flag when its
/// child is visited. The DFS stack can hold multiple edges to the same parent.
fn plan(root: &Node, target: Option<TensorId>) -> (Vec<&Node>, HashMap<TensorId, bool>) {
    let mut order = Vec::new();
    let mut needed = HashMap::new();
    let mut stack = vec![(root, false)];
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
        if target.is_none()
            || target == Some(node.id)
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

/// With a target, return only that input's cotangent (None if unused).
/// Without a target, accumulate into the graph's persistent leaf slots.
/// The caller installs the reverse-mode guard and disables recording.
pub(super) fn run(
    output: &Output,
    seed: Option<&Tensor>,
    target: Option<TensorId>,
    op: &'static str,
) -> Result<Option<Tensor>> {
    if output.root.is_none() && target.is_none() {
        return Err(Error::Autograd(AutogradError {
            kind: AutogradErrorKind::NoGraph,
            op: "backward",
            dtype: output.dtype,
            reason: "output has no gradient history".into(),
        }));
    }
    let initial = seed_for(output, seed, op)?;
    let Some(root) = output.root.as_deref() else {
        return Ok(None);
    };
    let (order, needed) = plan(root, target);
    if order.is_empty() {
        return Ok(None);
    }
    let mut pending = HashMap::from([(root.id, initial)]);
    let mut updates = Vec::new();
    for node in order.into_iter().rev() {
        let grad = pending
            .remove(&node.id)
            .expect("every planned node has an incoming gradient");
        if target == Some(node.id) {
            return Ok(Some(grad));
        }
        match &node.kind {
            NodeKind::Leaf { slot: Some(slot) } => updates.push((node.id, slot, grad)),
            NodeKind::Leaf { slot: None } => {
                return Err(Error::Autograd(AutogradError {
                    kind: AutogradErrorKind::HigherOrderUnsupported,
                    op,
                    dtype: grad.dtype(),
                    reason: "cannot accumulate gradients into a function transform input".into(),
                }));
            }
            NodeKind::Op { inputs, rule } => {
                for (position, parent) in inputs.iter().enumerate() {
                    let Some(parent) = parent else { continue };
                    if !needed[&parent.id] {
                        continue;
                    }
                    let contribution = rules::apply(rule, position, &grad)?;
                    match pending.entry(parent.id) {
                        Entry::Vacant(entry) => {
                            entry.insert(contribution);
                        }
                        Entry::Occupied(mut entry) => {
                            let total = entry.get().add(&contribution)?;
                            entry.insert(total);
                        }
                    }
                }
            }
        }
    }
    commit(updates)?;
    Ok(None)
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
        let (order, needed) = plan(root, Some(x.id()));
        assert_eq!(order.len(), 4); // x, x², x²*y², x²*y²+x²
        assert!(!needed[&right.id()] && !needed[&y.id()]);
        assert_eq!(order.first().expect("x").id, x.id());
        assert_eq!(order.last().expect("root").id, out.id());
        Ok(())
    }
}
