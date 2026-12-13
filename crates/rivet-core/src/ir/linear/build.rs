use super::nonlinear::{self, Source};
use super::{
    Action, Draft, LinearMap, LinearOp, Primitive, Program, TangentId, TensorSpec,
    VerifiedLinearProgram, fragment::Fragment, invalid,
};
use crate::autograd::{
    ArithmeticRule, IndexRule,
    engine::plan::{BackwardPlan, SKIP},
    graph::{Node, NodeKind, SavedTensor, VjpRule},
    mode, rules,
};
use crate::ir::CompiledRule;
use crate::{DType, Result, Shape, Tensor, TensorId};
use std::{collections::HashMap, sync::Arc};

// Scalar primitives default to CPU. A derivative coefficient follows the
// operand device, including constants introduced while staging a linear map.
fn coefficient_op(op: Primitive, input: &TensorSpec) -> Result<Primitive> {
    if input.device.is_cuda()
        && let Primitive::Scalar(value, dtype) = op
    {
        let constant = match dtype {
            DType::F32 => Tensor::full(value as f32, (), &input.device)?,
            DType::F64 => Tensor::full(value, (), &input.device)?,
            _ => return Err(invalid("scalar", 0, "unsupported derivative dtype")),
        };
        return Ok(Primitive::Constant(constant));
    }
    Ok(op)
}

/// A point-independent pair P(x) -> (y,r) and L(r,v) -> dy.
#[derive(Clone, Debug)]
pub struct LinearizedProgram {
    pub(super) primal: Program,
    pub(super) outputs: usize,
    pub(super) linear: VerifiedLinearProgram,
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
        let _record = mode::GradModeGuard::new(!active.id.is_eager());
        let args = xs
            .iter()
            .map(|x| {
                if let Some(node) = x.history() {
                    if !active.contains(&node.layer) {
                        return Err(crate::autograd::higher_order("linearize", x.dtype()));
                    }
                    if node.layer.id.is_eager() {
                        return Ok(x.detach());
                    }
                }
                Ok(x.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut result = self.primal.run(&args)?;
        let residuals = result.split_off(self.outputs);
        self.residual_schema();
        Ok((result, self.linear.bind(&residuals)?))
    }
}

impl Draft {
    fn diagonal(
        &mut self,
        op: &Primitive,
        ds: &[Option<TangentId>],
        output: &Shape,
        mut coefficient: impl FnMut(&mut Self, usize, &TensorSpec) -> Result<super::ResidualId>,
    ) -> Result<Option<TangentId>> {
        if matches!(op, Primitive::Powf(0.)) {
            return Ok(None);
        }
        if matches!(op, Primitive::Powf(1.)) {
            return Ok(ds[0]);
        }
        let mut total = None;
        for (pos, &d) in ds.iter().enumerate() {
            let Some(d) = d else { continue };
            if op.stops_input(pos) {
                continue;
            }
            let input = self.spec(d, self.specs.len())?.clone();
            let factor = coefficient(self, pos, &input)?;
            if let Primitive::Min(axes, keep) | Primitive::Max(axes, keep) = op {
                let weighted = self.apply(Action::Scale(factor), d)?;
                let term = self.apply(Action::Sum(axes.clone(), *keep), weighted)?;
                self.add(&mut total, term)?;
                continue;
            }
            let d = if let Primitive::Mean(axes, keep) = op {
                self.apply(Action::Sum(axes.clone(), *keep), d)?
            } else {
                self.expand(d, output)?
            };
            let term = self.apply(Action::Scale(factor), d)?;
            self.add(&mut total, term)?;
        }
        Ok(total)
    }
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
            if matches!(fragment, Fragment::EmptyIndex(_)) {
                return Ok(None);
            }
            if matches!(
                fragment,
                Fragment::Add | Fragment::Sub | Fragment::Product { .. }
            ) {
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
                self.specs.len() - self.inputs,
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
        self.linearize_one(None)
    }

    pub(super) fn linearize_one(&self, active: Option<usize>) -> Result<LinearizedProgram> {
        let ids = active.map_or_else(
            || (0..self.body.inputs.len()).collect::<Vec<_>>(),
            |id| vec![id],
        );
        self.linearize_selected(&ids, true, false)
    }

    // While a trace is live, an intermediate result can be a formal
    // parameter. Keep its original SSA identity through coefficient emission.
    pub(in crate::ir) fn linearize_selected(
        &self,
        targets: &[usize],
        prune: bool,
        reverse: bool,
    ) -> Result<LinearizedProgram> {
        let mut selected = vec![None; self.body.uses.len()];
        for (i, &id) in targets.iter().enumerate() {
            let slot = selected
                .get_mut(id)
                .ok_or_else(|| invalid("linearize", i, "unknown target"))?;
            // Float0 has no numerical direction, even when the dense API
            // supplies a positional placeholder for an integer input.
            if !self.body.plan.values[id].ty.has_tensor_tangent() {
                continue;
            }
            if slot.replace(i).is_some() {
                return Err(invalid("linearize", i, "repeated target identity"));
            }
        }
        let mut draft = Draft::new(
            &targets
                .iter()
                .map(|&id| self.spec(id).clone())
                .collect::<Vec<_>>(),
        );
        draft.reverse = reverse;
        let mut directions = selected[..self.body.inputs.len()]
            .iter()
            .map(|v| v.map(|i| draft.input(i)))
            .collect::<Vec<_>>();
        let mut saved = HashMap::new();
        let mut outputs = self.body.outputs.clone();
        let mut primal = crate::ir::Trace::copy_of(self)?;
        // Only a path to an active result may request a coefficient. The
        // primal program can still need values behind a stop boundary.
        let mut live = vec![false; self.body.uses.len()];
        for &id in &outputs {
            live[id] = true;
        }
        for (i, step) in self.body.steps.iter().enumerate().rev() {
            if selected[self.body.inputs.len() + i].is_none() && live[self.body.inputs.len() + i] {
                for (pos, &arg) in step.args.iter().enumerate() {
                    if !step.op.stops_input(pos) {
                        live[arg] = true;
                    }
                }
            }
        }
        for (i, step) in self.body.steps.iter().enumerate() {
            if let Some(pos) = selected[self.body.inputs.len() + i] {
                directions.push(Some(draft.input(pos)));
                continue;
            }
            if !self.body.plan.values[self.inputs().len() + i]
                .ty
                .has_tensor_tangent()
                || !live[self.body.inputs.len() + i]
            {
                directions.push(None);
                continue;
            }
            let ds = step
                .args
                .iter()
                .map(|&arg| directions[arg])
                .collect::<Vec<_>>();
            use crate::ir::LinearizeRule as L;
            let rule = step.op.rule().linearize;
            if ds.iter().all(Option::is_none)
                || rule == L::Zero
                || matches!(step.op, Primitive::Powf(0.))
            {
                directions.push(None);
                continue;
            }
            if rule == L::Guard {
                directions.push(ds[1]);
                continue;
            }
            let mut save = |b: &mut Draft, id: usize, spec: &TensorSpec| {
                *saved.entry(id).or_insert_with(|| {
                    outputs.push(id);
                    b.residual(spec.clone())
                })
            };
            if let (L::Checkpoint, Primitive::Remat(p)) = (rule, &step.op) {
                let input = step.args[0];
                let r = save(&mut draft, input, self.spec(input));
                let pair = Arc::new(p.linearize_selected(&[0], true, reverse)?);
                let d = ds[0].expect("live unary tangent");
                directions.push(Some(draft.push(LinearOp::Replay(pair, r, d, false))?));
                continue;
            }
            if let (L::Custom, Primitive::Custom(c)) = (rule, &step.op) {
                let result = draft.custom(c, step, &mut primal, &ds, save)?;
                directions.push(result);
                continue;
            }
            if let (L::Loop, Primitive::Loop(l)) = (rule, &step.op) {
                if l.info.input.is_some() {
                    let specs = step
                        .args
                        .iter()
                        .map(|&id| self.spec(id).clone())
                        .collect::<Vec<_>>();
                    let pair = l.expanded(&specs)?.linearize_selected(
                        &(0..specs.len()).collect::<Vec<_>>(),
                        true,
                        reverse,
                    )?;
                    let ids = pair
                        .primal()
                        .append_region(&mut primal, step.args.to_vec())?;
                    let rs = ids[1..]
                        .iter()
                        .map(|&id| save(&mut draft, id, primal.spec(id)))
                        .collect::<Vec<_>>();
                    directions.push(draft.embed(pair.linear(), &ds, &rs)?.remove(0));
                    continue;
                }

                let mut total = None;
                let rs = step
                    .args
                    .iter()
                    .map(|&id| save(&mut draft, id, self.spec(id)))
                    .collect::<Vec<_>>();
                for (i, d) in ds.iter().enumerate() {
                    if i > 0 && !l.fixed() {
                        break;
                    }
                    if l.info.counted && i == 1 {
                        continue;
                    }
                    if let Some(d) = d {
                        let call = l.linear_block(i);
                        let term = draft.push(LinearOp::Loop(call, rs.clone(), *d))?;
                        draft.add(&mut total, term)?;
                    }
                }
                directions.push(total);
                continue;
            }
            if let (L::Branch, Primitive::Branch(region)) = (rule, &step.op) {
                let result = draft.selection(region, step, &mut primal, &ds, save)?;
                directions.push(result);
                continue;
            }
            if rule == L::Matrix {
                let mut total = None;
                for (pos, &d) in ds.iter().enumerate() {
                    if let Some(d) = d {
                        let id = step.args[1 - pos];
                        let r = save(&mut draft, id, self.spec(id));
                        let value = draft.matrix(d, r, pos == 1, &step.spec.shape)?;
                        draft.add(&mut total, value)?;
                    }
                }
                directions.push(total);
                continue;
            }
            if rule == L::Diagonal {
                let result = draft.diagonal(&step.op, &ds, &step.spec.shape, |b, pos, input| {
                    let id = nonlinear::coefficient(
                        &step.op,
                        pos,
                        input,
                        |src| {
                            Ok(match src {
                                Source::Input(j) => step.args[j],
                                Source::Output => self.body.inputs.len() + i,
                            })
                        },
                        |op, args| {
                            let op = coefficient_op(op, input)?;
                            let spec = op.infer(
                                &args.iter().map(|&&a| primal.spec(a)).collect::<Vec<_>>(),
                            )?;
                            let ids = args.iter().map(|&&a| a).collect::<Vec<_>>();
                            primal.push(op, &ids, &spec)
                        },
                    )?;
                    Ok(save(b, id, primal.spec(id)))
                })?;
                directions.push(result);
                continue;
            }
            if rule != L::Direct {
                return Err(invalid(step.op.name(), i, "invalid linearization rule"));
            }
            let active = [ds[0].is_some(), ds.get(1).is_some_and(Option::is_some)];
            let fragment = Fragment::stage(&step.op, &step.args, self.spec(step.args[0]), active)?
                .ok_or_else(|| invalid(step.op.name(), i, "no direct linearization rule"))?;
            let result = draft.append(&fragment, &ds, &step.spec.shape, |b, _, &id| {
                Ok(save(b, id, self.spec(id)))
            })?;
            directions.push(result);
        }
        let roots = self
            .body
            .outputs
            .iter()
            .map(|&id| draft.result(directions[id], self.spec(id)))
            .collect::<Result<Vec<_>>>()?;
        let linear = draft.finish(roots)?;
        let primal = primal.finish(self.body.inputs.clone(), &outputs)?;
        let primal = if prune { primal.pruned() } else { primal };

        Ok(LinearizedProgram {
            primal,
            outputs: self.body.outputs.len(),
            linear,
        })
    }
}

fn eager_op(rule: &VjpRule, output: &Shape) -> Option<Primitive> {
    use crate::autograd::{ActivationRule as A, ArithmeticRule as B, ShapeRule as S};
    Some(match rule {
        VjpRule::Activation(A::Exp(_)) => Primitive::Exp,
        VjpRule::Activation(A::Log(_)) => Primitive::Log,
        VjpRule::Unary(u) => nonlinear::unary_op(u)?,
        VjpRule::Arithmetic(B::Div { .. }) => Primitive::Div,
        VjpRule::Arithmetic(B::Power { .. }) => Primitive::Pow,
        VjpRule::Arithmetic(B::Polar { angle, .. }) => nonlinear::polar(*angle),
        VjpRule::Arithmetic(B::Neg) => Primitive::Neg,
        VjpRule::Arithmetic(B::Sub) => Primitive::Sub,
        VjpRule::Shape(S::Reduce(r)) => r.primitive(output),
        VjpRule::Shape(S::Reshape(_) | S::Copy(_)) => Primitive::Reshape(output.clone()),
        VjpRule::Shape(S::Transpose(a, b)) => {
            let mut perm = (0..output.rank()).collect::<Vec<_>>();
            perm.swap(*a, *b);
            Primitive::Permute(perm)
        }
        VjpRule::Shape(S::Permute(inverse)) => {
            let mut perm = vec![0; inverse.len()];
            for (i, &j) in inverse.iter().enumerate() {
                perm[j] = i
            }
            Primitive::Permute(perm)
        }
        _ => return None,
    })
}

fn read(node: &Node, rule: &VjpRule, op: &Primitive, src: Source) -> Result<Tensor> {
    use crate::autograd::{ActivationRule as A, ArithmeticRule as B};
    let input = |pos| {
        let saved = match (rule, pos) {
            (VjpRule::Activation(A::Log(x)), 0) => Some(x),
            (VjpRule::Unary(u), 0) => u.forward().map(|(_, x)| x),
            (VjpRule::Arithmetic(B::Div { numerator, .. }), 0) => numerator.as_ref(),
            (VjpRule::Arithmetic(B::Div { denominator, .. }), 1) => Some(denominator),
            (VjpRule::Arithmetic(B::Polar { lhs, .. }), 0) => Some(lhs),
            (VjpRule::Arithmetic(B::Polar { rhs, .. }), 1) => Some(rhs),
            (VjpRule::Arithmetic(B::Power { base, .. }), 0) => Some(base),
            (VjpRule::Arithmetic(B::Power { exponent, .. }), 1) => Some(exponent),
            _ => None,
        }
        .ok_or_else(|| invalid(op.name(), pos, "missing saved operand"))?;
        rules::project_input(node, saved, pos)
    };
    match src {
        Source::Input(i) => input(i),
        Source::Output => match rule {
            VjpRule::Activation(A::Exp(y)) => rules::project_output(node, y),
            _ if op.arity() == 1 => op.execute(&[&input(0)?]),
            _ => op.execute(&[&input(0)?, &input(1)?]),
        },
    }
}

pub(crate) fn freeze_tape(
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
                let ds = plan.parents[cursor..cursor + edges.len()]
                    .iter()
                    .map(|&i| if i == SKIP { None } else { slots[i] })
                    .collect::<Vec<_>>();
                cursor += edges.len();
                let bind = |b: &mut Draft, v: Tensor, env: &mut Vec<Tensor>| {
                    let id = b.residual(TensorSpec::of(&v));
                    env.push(v);
                    Ok(id)
                };
                if let VjpRule::Custom(rule) = &trace.0 {
                    draft.frozen_custom(rule, &ds, &mut residuals, &trace.1)?
                } else if ds.iter().all(Option::is_none) {
                    None
                } else if let VjpRule::Arithmetic(ArithmeticRule::Weighted(rule)) = &trace.0 {
                    let mut total = None;
                    for (pos, &d) in ds.iter().enumerate() {
                        if let Some(d) = d
                            && let Some(c) = rule.linear_coefficient(node, pos)?
                        {
                            let term = draft.wide_scale(d, c, &mut residuals)?;
                            draft.add(&mut total, term)?;
                        }
                    }
                    total
                } else if let VjpRule::Norm(crate::autograd::NormRule::Cast(from)) = &trace.0 {
                    ds[0]
                        .map(|d| draft.apply(Action::Cast(*from, trace.2), d))
                        .transpose()?
                } else if let VjpRule::Index(rule) = &trace.0 {
                    let [Some(d)] = ds.as_slice() else {
                        return Err(invalid(node.op_name(), index, "expected a unary selection"));
                    };
                    match rule {
                        IndexRule::Empty(_) => None,
                        IndexRule::View(plan) => {
                            let (layout, reverse) = plan.coordinates();
                            Some(draft.slice(*d, layout, reverse, false, &trace.1)?)
                        }
                        IndexRule::Read(layout) => {
                            Some(draft.slice(*d, layout, &[], true, &trace.1)?)
                        }
                        _ => {
                            return Err(invalid(
                                node.op_name(),
                                index,
                                "no direct linearization rule",
                            ));
                        }
                    }
                } else if let VjpRule::Checkpoint(rule) = &trace.0 {
                    let inner = rule.freeze(node)?;
                    let actual = inner.program().output_specs();
                    if actual.len() != 1 || actual[0].shape != trace.1 || actual[0].dtype != trace.2
                    {
                        return Err(invalid(
                            "checkpoint",
                            index,
                            "recomputed output signature changed",
                        ));
                    }
                    draft.splice(inner, ds[0].expect("active checkpoint"), &mut residuals)?
                } else if let VjpRule::Compiled(CompiledRule::Host(host)) = &trace.0 {
                    let (program, values) = host.frozen_inputs(node)?;
                    draft.compiled(&program, &values, &ds, &mut residuals)?
                } else if let VjpRule::Unary(rule) = &trace.0
                    && let Some((local, saved)) = rule.forward()
                    && saved.storage.device().is_cuda()
                {
                    let x = rules::project_input(node, saved, 0)?;
                    let unit = Tensor::ones(x.shape(), DType::F64, x.device())?;
                    let coefficient = local.cuda_product(&x, &unit)?;
                    let d = ds[0].expect("active unary tangent");
                    Some(draft.wide_scale(d, coefficient, &mut residuals)?)
                } else if let Some(op) = eager_op(&trace.0, &trace.1) {
                    if nonlinear::supports(&op) {
                        draft.diagonal(&op, &ds, &trace.1, |b, pos, input| {
                            let value = nonlinear::coefficient(
                                &op,
                                pos,
                                input,
                                |src| read(node, &trace.0, &op, src),
                                |p, args| coefficient_op(p, input)?.execute(args),
                            )?;
                            bind(b, value, &mut residuals)
                        })?
                    } else if let Some(&d) = ds.iter().flatten().next() {
                        let input = draft.spec(d, draft.specs.len())?;
                        let frag = Fragment::stage(&op, &[], input, [true, true])?
                            .ok_or_else(|| invalid(op.name(), index, "missing view rule"))?;
                        draft.append(&frag, &ds, &trace.1, |_, _, _| unreachable!())?
                    } else {
                        None
                    }
                } else if let VjpRule::Shape(crate::autograd::ShapeRule::Stack(axis)) = &trace.0 {
                    // An operand occupies a single slice of the result. Its
                    // transpose is the corresponding indexed read.
                    let mut singleton = trace.1.dims().to_vec();
                    singleton[*axis] = 1;
                    let mut total = None;
                    for (pos, &d) in ds.iter().enumerate() {
                        let Some(d) = d else { continue };
                        let index = Tensor::from_slice(&[pos as i64], 1, &crate::Device::Cpu)?;
                        let place = super::index::IndexAction::placement(&trace.1, &index, *axis)?;
                        let source = draft.apply(Action::Reshape(singleton.clone().into()), d)?;
                        let part = draft.apply(Action::Index(place), source)?;
                        draft.add(&mut total, part)?;
                    }
                    total
                } else if let VjpRule::Scale(scale) = trace.0 {
                    draft.diagonal(&Primitive::Mul, &ds, &trace.1, |b, _, s| {
                        bind(
                            b,
                            coefficient_op(Primitive::Scalar(scale, s.dtype), s)?.execute(&[])?,
                            &mut residuals,
                        )
                    })?
                } else if matches!(trace.0, VjpRule::Add) {
                    draft.append(
                        &Fragment::<usize>::Add,
                        &ds,
                        &trace.1,
                        |_, _, _| unreachable!(),
                    )?
                } else if let VjpRule::Direct(_) | VjpRule::Product { .. } = &trace.0 {
                    let mut save =
                        |builder: &mut Draft, pos: usize, snapshot: &Arc<SavedTensor>| {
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
                        };
                    if let VjpRule::Product { lhs, rhs, .. } = &trace.0 {
                        let mut total = None;
                        for (pos, &d) in ds.iter().enumerate() {
                            if let Some(d) = d {
                                let value = if pos == 0 { rhs } else { lhs };
                                let r = save(
                                    &mut draft,
                                    1 - pos,
                                    value.as_ref().ok_or_else(|| {
                                        invalid("matmul", index, "missing factor")
                                    })?,
                                )?;
                                let term = draft.matrix(d, r, pos == 1, &trace.1)?;
                                draft.add(&mut total, term)?;
                            }
                        }
                        total
                    } else {
                        let VjpRule::Direct(fragment) = &trace.0 else {
                            unreachable!()
                        };
                        draft.append(fragment, &ds, &trace.1, save)?
                    }
                } else {
                    return Err(invalid(
                        node.op_name(),
                        index,
                        "no direct linearization rule",
                    ));
                }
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

/// A missing batch rule is reported before any coefficient is evaluated.
/// Once the direct path is selected, validation and kernel errors propagate.
pub(crate) fn batch_restriction(plan: &BackwardPlan<Arc<Node>>) -> Option<String> {
    for (index, step) in plan.steps.iter().enumerate() {
        let node = &step.node;
        let NodeKind::Op { rule, .. } = &node.kind else {
            continue;
        };
        if node.extras.get().is_some() {
            return Some(format!(
                "{} at {index} has per-sweep instrumentation",
                node.op_name()
            ));
        }
        if let VjpRule::Linearized(trace) = rule
            && (matches!(
                trace.0,
                VjpRule::Scale(_) | VjpRule::Add | VjpRule::Product { .. } | VjpRule::Direct(_)
            ) || eager_op(&trace.0, &trace.1).is_some())
        {
            continue;
        }
        return Some(format!(
            "{} at {index} requires individual sweeps",
            node.op_name()
        ));
    }
    None
}
