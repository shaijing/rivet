//! Factor P(x) -> (y,r), L(r,d) into P'(x) -> (y,s), L(R(s),d).
//! Only the coefficient prefix changes. R never receives a direction.
use super::{LinearizedProgram, Primitive, Program, Trace, VerifiedLinearProgram};
use crate::Result;
use crate::ir::{
    LinearizeRule, PartialEvalRule, ResidualInfo, ResidualSchema, ResidualSource, residual::bytes,
};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RematPolicy {
    #[default]
    SaveAll,
    RecomputeAll,
    SaveMatmul,
    SaveExpensiveOps,
    /// Maximum logical activation bytes. Input handles and literals are free.
    MemoryBudget(usize),
}

fn expensive(op: &Primitive) -> bool {
    matches!(
        op.rule().linearize,
        LinearizeRule::Diagonal | LinearizeRule::Matrix | LinearizeRule::Factor
    ) || matches!(op, Primitive::Sum(..) | Primitive::IndexedAdd(_))
}

// Walk backwards only through coefficients that have to be reconstructed.
// Opaque regions, keyed draws and runtime checks are hard boundaries.
fn frontier(p: &Program, roots: &[usize], keep: &[bool]) -> (Vec<usize>, Vec<bool>) {
    let n = p.inputs().len();
    let mut live = vec![false; p.body.uses.len()];
    let mut saved = vec![];
    for &id in roots {
        live[id] = true
    }
    for id in (0..live.len()).rev() {
        if !live[id] {
            continue;
        }
        if id < n
            || keep[id]
            || p.body.steps[id - n].op.rule().partial_eval == PartialEvalRule::Runtime
        {
            live[id] = false;
            saved.push(id);
        } else {
            for &arg in &p.body.steps[id - n].args {
                live[arg] = true
            }
        }
    }
    saved.reverse();
    (saved, live)
}

fn select(p: &Program, roots: &[usize], policy: RematPolicy) -> Result<(Vec<usize>, Vec<bool>)> {
    let n = p.inputs().len();
    let mut keep = vec![false; p.body.uses.len()];
    match policy {
        RematPolicy::RecomputeAll => {}
        RematPolicy::SaveAll => unreachable!("no recovery needed"),
        RematPolicy::SaveMatmul | RematPolicy::SaveExpensiveOps => {
            for (i, s) in p.body.steps.iter().enumerate() {
                keep[n + i] = if policy == RematPolicy::SaveMatmul {
                    matches!(s.op, Primitive::Matmul)
                } else {
                    expensive(&s.op)
                };
            }
        }
        RematPolicy::MemoryBudget(mut remaining) => {
            let charge = |ids: &[usize]| {
                ids.iter()
                    .copied()
                    .filter(|&id| {
                        id >= n
                            && !matches!(
                                p.body.steps[id - n].op,
                                Primitive::Constant(_) | Primitive::Scalar(..)
                            )
                    })
                    .map(|id| bytes(p.spec(id)) as u128)
                    .sum::<u128>()
            };
            if charge(roots) <= remaining as u128 {
                for &id in roots {
                    keep[id] = true
                }
                return Ok(frontier(p, roots, &keep));
            }
            // Prefer a cheap cut over effectful values when direct retention
            // would exceed the limit. The common pure case needs only one walk.
            let (mut required, mut live) = frontier(p, roots, &keep);
            if charge(&required) > remaining as u128 {
                keep = super::budget::required_cut(p, roots, remaining)?;
                (required, live) = frontier(p, roots, &keep);
            }
            remaining -= charge(&required) as usize;
            let mut candidates = (n..live.len())
                .filter(|&id| {
                    live[id]
                        && !matches!(
                            p.body.steps[id - n].op,
                            Primitive::Scalar(..) | Primitive::Constant(_)
                        )
                })
                .collect::<Vec<_>>();
            candidates.sort_unstable_by_key(|&id| {
                let op = &p.body.steps[id - n].op;
                std::cmp::Reverse((
                    matches!(op, Primitive::Matmul),
                    expensive(op),
                    crate::ir::residual::work(p, id)
                        .saturating_mul(p.body.uses[id] as u64)
                        .saturating_mul(1024)
                        / (bytes(p.spec(id)).max(1) as u64),
                    id,
                ))
            });
            for id in candidates {
                let cost = bytes(p.spec(id));
                if cost <= remaining {
                    keep[id] = true;
                    remaining -= cost;
                }
            }
        }
    }
    Ok(frontier(p, roots, &keep))
}

/// Compute linear consumers of each retained input through a shared recovery DAG.
pub(super) fn forwarded_uses(recovery: &Program, uses: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    let mut slots = vec![std::collections::BTreeSet::new(); recovery.body.uses.len()];
    for (&id, users) in recovery.outputs().iter().zip(uses) {
        slots[id].extend(users)
    }
    let n = recovery.inputs().len();
    for (i, step) in recovery.body.steps.iter().enumerate().rev() {
        let users = std::mem::take(&mut slots[n + i]);
        for &arg in &step.args {
            slots[arg].extend(users.iter().copied())
        }
    }
    slots
        .into_iter()
        .take(n)
        .map(|s| s.into_iter().collect())
        .collect()
}

pub(super) fn compose(recovery: &Program, linear: &Program) -> Result<Program> {
    let n = recovery.inputs().len();
    let mut inputs = recovery.inputs().to_vec();
    inputs.extend_from_slice(&linear.inputs()[recovery.outputs().len()..]);
    let mut trace = Trace::new(&inputs)?;
    // Place each pure coefficient immediately before its first use.
    // Forward and reverse sweeps can demand the same DAG in different orders.
    let r = recovery.outputs().len();
    let mut available = vec![None; recovery.body.uses.len()];
    for (i, v) in available.iter_mut().take(n).enumerate() {
        *v = Some(i)
    }
    let mut pending = Vec::new();
    let mut slots = vec![None; r];
    slots.extend((n..inputs.len()).map(Some));
    let mut materialize =
        |id: usize, trace: &mut Trace, slots: &mut [Option<usize>]| -> Result<usize> {
            if let Some(value) = slots[id] {
                return Ok(value);
            }
            let root = recovery.outputs()[id];
            pending.push(root);
            while let Some(&v) = pending.last() {
                if available[v].is_some() {
                    pending.pop();
                    continue;
                }
                let step = &recovery.body.steps[v - n];
                if let Some(&dependency) = step.args.iter().find(|&&i| available[i].is_none()) {
                    pending.push(dependency);
                    continue;
                }
                let args = step
                    .args
                    .iter()
                    .map(|&i| available[i].expect("ready coefficient"))
                    .collect::<Vec<_>>();
                available[v] = Some(trace.push(step.op.clone(), &args, &step.spec)?);
                pending.pop();
            }
            slots[id] = available[root];
            Ok(available[root].expect("resolved coefficient"))
        };
    for group in linear.groups() {
        let args = group[0]
            .args
            .iter()
            .map(|&id| materialize(id, &mut trace, &mut slots))
            .collect::<Result<Vec<_>>>()?;
        slots.extend(trace.push_group(group, &args)?.into_iter().map(Some));
    }
    let outputs = linear
        .outputs()
        .iter()
        .map(|&id| materialize(id, &mut trace, &mut slots))
        .collect::<Result<Vec<_>>>()?;
    trace.finish(inputs, &outputs)
}

impl VerifiedLinearProgram {
    // Called only on freshly published proofs, before sharing them.
    pub(super) fn recover(&mut self, recovery: Program) -> Result<()> {
        if recovery.output_specs() != self.0.residuals {
            return Err(crate::ir::invalid("recovery signature mismatch"));
        }
        let code = Arc::get_mut(&mut self.0)
            .ok_or_else(|| crate::ir::invalid("cannot change shared linear program"))?;
        code.lowered = compose(&recovery, &code.lowered)?;
        code.recovery = Some(recovery);
        Ok(())
    }
}

impl LinearizedProgram {
    pub fn residual_schema(&self) -> &ResidualSchema {
        self.linear.0.schema.get_or_init(|| {
            let (outputs, ids) = self.primal.outputs().split_at(self.outputs);
            let saved = ids
                .iter()
                .zip(self.linear.residual_uses())
                .map(|(&id, uses)| ResidualInfo::new(&self.primal, id, outputs, uses))
                .collect();
            ResidualSchema::new(&self.primal, self.outputs, saved, vec![])
        })
    }

    pub(in crate::ir) fn rematerialize(mut self, policy: RematPolicy) -> Result<Self> {
        if policy == RematPolicy::SaveAll {
            return Ok(self);
        }
        let p = &self.primal;
        let (outputs, roots) = p.outputs().split_at(self.outputs);
        if roots.is_empty() {
            return Ok(self);
        }
        let (saved, live) = select(p, roots, policy)?;
        if !live.iter().any(|&used| used) {
            return Ok(self);
        }
        let recovery = p.subprogram(saved.iter().copied(), &live, roots)?;
        let mut recomputed = vec![];
        for (&id, users) in roots.iter().zip(self.linear.residual_uses()) {
            if !live[id] {
                continue;
            }
            let mut info = ResidualInfo::new(p, id, outputs, users);
            let crate::ir::portable::Producer::Operation { operation, .. } =
                p.body.plan.values[id].producer
            else {
                unreachable!("inputs are always forwarded")
            };
            info.source = ResidualSource::Recomputed(operation);
            recomputed.push(info)
        }
        self.linear.recover(recovery)?;
        let entries = saved
            .iter()
            .zip(self.linear.residual_uses())
            .map(|(&id, uses)| ResidualInfo::new(p, id, outputs, uses))
            .collect();
        let schema =
            ResidualSchema::new(p, self.outputs, entries, recomputed).with_replay(p, &live);
        self.linear
            .0
            .schema
            .set(schema)
            .expect("fresh linearization");
        let returns = outputs.iter().chain(&saved).copied().collect::<Vec<_>>();
        self.primal = p.pruned_outputs(&returns);
        Ok(self)
    }
}

impl Program {
    pub fn linearize_with_policy(&self, policy: RematPolicy) -> Result<LinearizedProgram> {
        self.linearize()?.rematerialize(policy)
    }
}
