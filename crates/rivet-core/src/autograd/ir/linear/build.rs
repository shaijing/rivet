use super::{
    Action, Draft, LinearMap, LinearOp, Primitive, Program, TangentId, TensorSpec,
    VerifiedLinearProgram, fragment::Fragment, invalid,
};
use crate::autograd::{
    engine::plan::{BackwardPlan, SKIP},
    graph::{Node, NodeKind, VjpRule},
    mode, rules,
};
use crate::{Result, Shape, Tensor, TensorId};
use std::{collections::HashMap, sync::Arc};

/// A point-independent pair P(x) -> (y,r) and L(r,v) -> dy.
#[derive(Clone, Debug)]
pub struct LinearizedProgram {
    primal: Program,
    outputs: usize,
    linear: VerifiedLinearProgram,
}

impl LinearizedProgram {
    pub fn primal(&self) -> &Program {
        &self.primal
    }
    pub fn linear(&self) -> &VerifiedLinearProgram {
        &self.linear
    }
    pub fn run(&self, xs: &[Tensor]) -> Result<(Vec<Tensor>, LinearMap)> {
        let active = mode::active();
        let _record = mode::GradModeGuard::new(active.id != 0);
        let args = xs
            .iter()
            .map(|x| {
                if let Some(node) = x.history() {
                    if !active.contains(&node.layer) {
                        return Err(crate::autograd::higher_order("linearize", x.dtype()));
                    }
                    if node.layer.id == 0 {
                        return Ok(x.detach());
                    }
                }
                Ok(x.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut result = self.primal.run(&args)?;
        let residuals = result.split_off(self.outputs);
        Ok((result, self.linear.bind(&residuals)?))
    }
}

impl Draft {
    fn append<R: Clone>(
        &mut self,
        fragment: &Fragment<R>,
        operands: &[Option<TangentId>],
        output: &Shape,
        mut save: impl FnMut(&mut Self, usize, &R) -> Result<super::ResidualId>,
    ) -> Result<Option<TangentId>> {
        let mut total = None;
        for (i, &d) in operands.iter().enumerate() {
            let Some(mut d) = d else {
                continue;
            };
            if matches!(fragment, Fragment::Add | Fragment::Product { .. }) {
                d = self.expand(d, output)?;
            }
            if let Some(action) = fragment.action(i, output)? {
                let action = match action {
                    Action::Scale(r) => Action::Scale(save(self, 1 - i, r)?),
                    other => other.map(|_| unreachable!()),
                };
                d = self.apply(action, d)?;
            }
            self.add(&mut total, d)?;
        }
        Ok(total)
    }
    fn result(&mut self, slot: Option<TangentId>, spec: &TensorSpec) -> Result<TangentId> {
        match slot {
            Some(v) if self.spec(v, self.specs.len())? == spec => Ok(v),
            Some(_) => Err(invalid(
                "return",
                self.ops.len(),
                "result signature mismatch",
            )),
            None => self.push(LinearOp::Zero(spec.clone())),
        }
    }
}

impl Program {
    /// Emit linear instructions while walking primal SSA, without tracing a
    /// dummy direction. The primal program exposes only live coefficients.
    pub fn linearize(&self) -> Result<LinearizedProgram> {
        self.validate()?;
        let mut draft = Draft::new(&self.inputs);
        let mut directions = (0..self.inputs.len())
            .map(|i| Some(draft.input(i)))
            .collect::<Vec<_>>();
        let mut saved = HashMap::new();
        let mut outputs = self.outputs.clone();
        // Only a path to an active result may request a coefficient. The
        // primal program can still need values behind a stop boundary.
        let mut live = vec![false; self.uses.len()];
        for &id in &outputs {
            live[id] = true;
        }
        for (i, step) in self.steps.iter().enumerate().rev() {
            if live[self.inputs.len() + i] && !matches!(step.op, Primitive::StopGradient) {
                for &arg in &step.args {
                    live[arg] = true;
                }
            }
        }
        for (i, step) in self.steps.iter().enumerate() {
            if !live[self.inputs.len() + i] {
                directions.push(None);
                continue;
            }
            let ds = step
                .args
                .iter()
                .map(|&arg| directions[arg])
                .collect::<Vec<_>>();
            if ds.iter().all(Option::is_none) || matches!(step.op, Primitive::StopGradient) {
                directions.push(None);
                continue;
            }
            let active = [ds[0].is_some(), ds.get(1).is_some_and(Option::is_some)];
            let fragment =
                Fragment::stage(&step.op, &step.args, &self.spec(step.args[0]).shape, active)?
                    .ok_or_else(|| invalid(step.op.name(), i, "no direct linearization rule"))?;
            let result = draft.append(&fragment, &ds, &step.spec.shape, |b, _, &id| {
                Ok(*saved.entry(id).or_insert_with(|| {
                    outputs.push(id);
                    b.residual(self.spec(id).clone())
                }))
            })?;
            directions.push(result);
        }
        let roots = self
            .outputs
            .iter()
            .map(|&id| draft.result(directions[id], self.spec(id)))
            .collect::<Result<Vec<_>>>()?;
        let linear = draft.finish(roots)?;
        let primal = Program::new(self.inputs.clone(), self.steps.clone(), outputs).pruned();
        primal.validate()?;
        Ok(LinearizedProgram {
            primal,
            outputs: self.outputs.len(),
            linear,
        })
    }
}

pub(in crate::autograd) fn freeze_tape(
    plan: &BackwardPlan<Arc<Node>>,
    inputs: &[(TensorId, TensorSpec)],
    outputs: &[TensorSpec],
) -> Result<LinearMap> {
    let mut draft = Draft::new(&inputs.iter().map(|(_, s)| s.clone()).collect::<Vec<_>>());
    let mut slots = Vec::with_capacity(plan.steps.len());
    let mut cursor = 0;
    let mut saved = HashMap::new();
    let mut residuals = Vec::new();
    for (index, step) in plan.steps.iter().enumerate() {
        let node = &step.node;
        let slot = match &node.kind {
            NodeKind::Leaf { .. } => {
                let pos = inputs
                    .binary_search_by_key(&node.id, |t| t.0)
                    .map_err(|_| invalid("leaf", index, "not an input"))?;
                Some(draft.input(pos))
            }
            NodeKind::Op {
                inputs: edges,
                rule,
            } => {
                let VjpRule::Linearized(trace) = rule else {
                    return Err(invalid("tape", index, "missing output signature"));
                };
                let VjpRule::Direct(fragment) = &trace.0 else {
                    return Err(invalid(
                        node.op_name(),
                        index,
                        "no direct linearization rule",
                    ));
                };
                let ds = plan.parents[cursor..cursor + edges.len()]
                    .iter()
                    .map(|&i| if i == SKIP { None } else { slots[i] })
                    .collect::<Vec<_>>();
                cursor += edges.len();
                draft.append(fragment, &ds, &trace.1, |builder, pos, snapshot| {
                    // A graph value may have several uses. Constant snapshots
                    // without an edge can only be coalesced by shared identity.
                    let key = match &edges[pos] {
                        Some(parent) => (Some(parent.id), 0),
                        None => (None, Arc::as_ptr(snapshot).addr()),
                    };
                    if let Some(&id) = saved.get(&key) {
                        return Ok(id);
                    }
                    let value = rules::project_input(node, snapshot, pos)?;
                    let id = builder.residual(TensorSpec::of(&value));
                    saved.insert(key, id);
                    residuals.push(value);
                    Ok(id)
                })?
            }
        };
        slots.push(slot);
    }
    let roots = plan
        .roots
        .iter()
        .zip(outputs)
        .map(|(&i, s)| draft.result(if i == SKIP { None } else { slots[i] }, s))
        .collect::<Result<_>>()?;
    draft.finish(roots)?.bind(&residuals)
}
