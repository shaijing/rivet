//! A fixed linearization propagates tangent values in primal topological
//! order. Neither the callback nor its mutable environment is retained.
use super::{Target, TransformError, core_error, trace_many, vjp};
use crate::autograd::engine::plan::{self, BackwardPlan, SKIP};
use crate::autograd::graph::{Node, NodeKind, ProductOp, VjpRule};
use crate::autograd::{self, ActivationRule, ArithmeticRule, ShapeRule, mode, rules};
use crate::{DType, Device, Error, Result, Shape, Tensor};
use std::sync::Arc;

/// Reusable linear function at fixed primals. Outputs follow callback order.
pub struct Linearization {
    plan: BackwardPlan<Arc<Node>>,
    inputs: Vec<Target>,
    outputs: Vec<autograd::Output>,
    uses: Vec<usize>,
}

pub fn try_linearize_many<F, E>(
    f: F,
    inputs: &[Tensor],
) -> std::result::Result<(Vec<Tensor>, Linearization), TransformError<E>>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    let (values, mut trace) = trace_many(f, inputs, true)?;
    let plan = plan::build(
        &trace.outputs,
        autograd::Destination::Transform(&trace.ids),
        Arc::clone,
    );
    let mut uses = vec![0; plan.steps.len()];
    for &slot in plan.parents.iter().chain(&plan.roots) {
        if slot != SKIP {
            uses[slot] += 1;
        }
    }
    // The plan owns precisely the reachable steps. Keep output metadata
    // for validation without retaining unrelated or constant graphs.
    for output in &mut trace.outputs {
        output.root = None;
    }
    let linear = Linearization {
        plan,
        inputs: trace.targets,
        outputs: trace.outputs,
        uses,
    };
    Ok((values, linear))
}

/// Record a multi-input function once for subsequent tangent sweeps.
pub fn linearize_many<F>(f: F, inputs: &[Tensor]) -> Result<(Vec<Tensor>, Linearization)>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_linearize_many(f, inputs).map_err(core_error)
}

/// Record a single-input function. Call `apply_one` with a new direction.
pub fn linearize<F>(f: F, x: &Tensor) -> Result<(Tensor, Linearization)>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let (mut values, lin) = linearize_many(|xs| Ok(vec![f(&xs[0])?]), std::slice::from_ref(x))?;
    Ok((values.pop().expect("one result"), lin))
}

pub fn try_jvp_many<F, E>(
    f: F,
    inputs: &[Tensor],
    tangents: &[Tensor],
) -> std::result::Result<(Vec<Tensor>, Vec<Tensor>), TransformError<E>>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    let (values, linear) = try_linearize_many(f, inputs)?;
    Ok((values, linear.apply(tangents)?))
}

pub fn jvp_many<F>(
    f: F,
    inputs: &[Tensor],
    tangents: &[Tensor],
) -> Result<(Vec<Tensor>, Vec<Tensor>)>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_jvp_many(f, inputs, tangents).map_err(core_error)
}

/// Return the primal value and the Jacobian applied to a direction.
pub fn jvp<F>(f: F, x: &Tensor, direction: &Tensor) -> Result<(Tensor, Tensor)>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let (value, linear) = linearize(f, x)?;
    Ok((value, linear.apply_one(direction)?))
}

/// Transpose a promised linear function using one concrete trace.
/// The returned map accepts an output cotangent and returns an input cotangent.
pub fn linear_transpose<F>(f: F, x: &Tensor) -> Result<impl Fn(&Tensor) -> Result<Tensor> + use<F>>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let (_, linear) = linearize(f, x)?;
    Ok(move |seed: &Tensor| linear.transpose_one(seed))
}

/// Transpose a multi-input linear function. Seed and result slots follow
/// the original output and input order, including repeated positions.
pub fn linear_transpose_many<F>(
    f: F,
    xs: &[Tensor],
) -> Result<impl Fn(&[Tensor]) -> Result<Vec<Tensor>> + use<F>>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    let (_, linear) = linearize_many(f, xs)?;
    Ok(move |seeds: &[Tensor]| linear.transpose(seeds))
}

impl Linearization {
    /// Traverse this exact linearization in reverse, sharing its primal
    /// residuals and topology with every forward sweep.
    pub fn transpose(&self, seeds: &[Tensor]) -> Result<Vec<Tensor>> {
        const OP: &str = "linear_transpose";
        let active = mode::active();
        if !active.contains_id(self.outputs[0].parent) {
            return Err(autograd::higher_order(OP, self.inputs[0].dtype));
        }
        if seeds.len() != self.outputs.len() {
            return Err(Error::InvalidArgument {
                op: OP,
                reason: "expected one cotangent per output",
            });
        }
        let _precision = autograd::AutocastGuard::new(None);
        let _reverse = mode::reverse(OP, self.inputs[0].dtype, active.id)?;
        let _recording = mode::GradModeGuard::new(active.id != 0);
        let mut table =
            autograd::engine::traverse(&self.plan, &self.outputs, |i| Some(&seeds[i]), OP, false)?;
        self.inputs
            .iter()
            .map(|t| t.gradient(table.remove(&t.id)))
            .collect()
    }

    /// Single-input, single-output version of [Self::transpose].
    pub fn transpose_one(&self, seed: &Tensor) -> Result<Tensor> {
        if self.inputs.len() != 1 || self.outputs.len() != 1 {
            return Err(Error::InvalidArgument {
                op: "linear_transpose",
                reason: "expected one input and one output",
            });
        }
        Ok(self.transpose(std::slice::from_ref(seed))?.remove(0))
    }

    pub fn apply_one(&self, direction: &Tensor) -> Result<Tensor> {
        if self.outputs.len() != 1 {
            return Err(Error::InvalidArgument {
                op: "linearize",
                reason: "apply_one requires one output",
            });
        }
        Ok(self.apply(std::slice::from_ref(direction))?.remove(0))
    }

    /// Apply one direction per input. The primal callback is never replayed.
    pub fn apply(&self, directions: &[Tensor]) -> Result<Vec<Tensor>> {
        let _precision = autograd::AutocastGuard::new(None);
        let active = mode::active();
        if !active.contains_id(self.outputs[0].parent) {
            return Err(autograd::higher_order("linearize", self.inputs[0].dtype));
        }
        if self.inputs.len() != directions.len() {
            return Err(Error::InvalidArgument {
                op: "jvp",
                reason: "expected one direction per input",
            });
        }
        for (i, (input, d)) in self.inputs.iter().zip(directions).enumerate() {
            if d.shape() != &input.shape
                || d.dtype() != input.dtype
                || !d.device().same_device(&input.device)
            {
                return Err(Error::Autograd(autograd::AutogradError {
                    kind: autograd::AutogradErrorKind::SeedMismatch,
                    op: "jvp",
                    dtype: input.dtype,
                    reason: format!(
                        "input {i} expected tangent {:?} {} on {:?}, got {:?} {} on {:?}",
                        input.shape.dims(),
                        input.dtype.name(),
                        input.device,
                        d.dims(),
                        d.dtype().name(),
                        d.device()
                    )
                    .into(),
                }));
            }
            if d.history().is_some_and(|n| !active.contains(&n.layer)) {
                return Err(autograd::higher_order("jvp", d.dtype()));
            }
        }
        let _recording = mode::GradModeGuard::new(active.id != 0);
        let mut uses = self.uses.clone();
        let mut slots = Vec::<Option<Tensor>>::with_capacity(uses.len());
        let mut cursor = 0;
        for step in &self.plan.steps {
            let node = step.node.as_ref();
            let tangent = match &node.kind {
                NodeKind::Leaf { .. } => {
                    let i = self
                        .inputs
                        .binary_search_by_key(&node.id, |t| t.id)
                        .expect("planned input");
                    let d = &directions[i];
                    if d.history().is_some_and(|n| n.layer.id == 0) {
                        d.detach()
                    } else {
                        d.clone()
                    }
                }
                NodeKind::Op { inputs, rule } => {
                    let edges = &self.plan.parents[cursor..cursor + inputs.len()];
                    cursor += inputs.len();
                    let VjpRule::Linearized(trace) = rule else {
                        return Err(autograd::higher_order("jvp", self.inputs[0].dtype));
                    };
                    let (rule, shape, dtype) = &**trace;
                    if let Some(custom) = rule.custom() {
                        let directions = edges
                            .iter()
                            .map(|&slot| {
                                if slot == SKIP {
                                    None
                                } else {
                                    slots[slot].as_ref()
                                }
                            })
                            .collect::<Vec<_>>();
                        let output = custom.push(&directions)?;
                        for &slot in edges {
                            if slot != SKIP {
                                uses[slot] -= 1;
                                if uses[slot] == 0 {
                                    slots[slot] = None;
                                }
                            }
                        }
                        slots.push(Some(output));
                        continue;
                    }
                    let mut sum: Option<Tensor> = None;
                    for (i, &slot) in edges.iter().enumerate() {
                        if slot == SKIP {
                            continue;
                        }
                        let d = slots[slot].as_ref().expect("live tangent");
                        let term = push(node, rule, i, d, shape, *dtype)?;
                        if term.shape() != shape
                            || term.dtype() != *dtype
                            || !term.device().same_device(d.device())
                        {
                            return Err(Error::Autograd(autograd::AutogradError{
                                kind:autograd::AutogradErrorKind::BackwardUnsupported,
                                op:"jvp",dtype:*dtype,
                                reason:format!("node {:?}, argument {i} produced tangent {:?} {} on {:?}, expected {:?} {} on {:?}",node.id,term.dims(),term.dtype().name(),term.device(),shape.dims(),dtype.name(),d.device()).into(),
                            }));
                        }
                        sum = Some(match sum {
                            Some(v) => v.add(&term)?,
                            None => term,
                        });
                        uses[slot] -= 1;
                        if uses[slot] == 0 {
                            slots[slot] = None;
                        }
                    }
                    sum.expect("every planned operation has a live input")
                }
            };
            slots.push(Some(tangent));
        }
        self.plan
            .roots
            .iter()
            .zip(&self.outputs)
            .map(|(&slot, t)| {
                if slot == SKIP {
                    Tensor::zeros(&t.shape, t.dtype, &t.device)
                } else {
                    Ok(slots[slot].as_ref().expect("live output").clone())
                }
            })
            .collect()
    }
}

fn push(
    node: &Node,
    rule: &VjpRule,
    i: usize,
    d: &Tensor,
    shape: &Shape,
    dtype: DType,
) -> Result<Tensor> {
    use VjpRule::*;
    match rule {
        Mixed(rule) => rule.push(node, i, d),
        Add => Ok(d.clone()),
        Norm(autograd::NormRule::Cast(_)) => rules::cast(d, dtype),
        Statistics(stat) if mode::active().id == 0 => stat.push(i, d),
        SumAll { .. } => d.sum_all(),
        Arithmetic(ArithmeticRule::Broadcast(_)) => d.broadcast_as(shape),
        Product { lhs, rhs, op } => {
            let other = if i == 0 { rhs } else { lhs };
            let other =
                rules::project_input(node, other.as_deref().expect("opposite factor"), 1 - i)?;
            let (a, b) = if i == 0 { (d, &other) } else { (&other, d) };
            match op {
                ProductOp::Mul => a.mul(b),
                ProductOp::Dot => a.dot(b),
                ProductOp::Matmul if a.rank() == 2 => a.matmul(b),
                ProductOp::Matmul => a.broadcast_matmul(b),
            }
        }
        Shape(ShapeRule::Reshape(_)) => d.reshape(shape),
        Shape(ShapeRule::Permute(inverse)) => {
            let mut axes = vec![0; inverse.len()];
            for (from, &to) in inverse.iter().enumerate() {
                axes[to] = from;
            }
            d.permute(&axes)
        }
        Shape(ShapeRule::Cumsum(axis)) => d.cumsum(*axis),
        Shape(ShapeRule::Reduce(reduction)) => reduction.push(d, shape),
        Shape(ShapeRule::EmptyProduct(_)) => Tensor::zeros(shape, dtype, d.device()),
        Shape(ShapeRule::Diag(offset)) => d.diag(*offset),
        Shape(
            ShapeRule::Transpose(..)
            | ShapeRule::Flip(_)
            | ShapeRule::Triangle(..)
            | ShapeRule::Copy(_),
        ) => rules::apply(node, rule, i, d),
        // Diagonal Jacobians and symmetric softmax Jacobians act identically
        // on primal directions and on cotangents.
        Unary(_)
        | Arithmetic(_)
        | Scale(_)
        | Activation(
            ActivationRule::Exp(_)
            | ActivationRule::Log(_)
            | ActivationRule::Relu(_)
            | ActivationRule::Where(_)
            | ActivationRule::Softmax { .. }
            | ActivationRule::MaskedSoftmax { .. }
            | ActivationRule::ScaledSoftmax { .. },
        ) => rules::apply(node, rule, i, d),
        _ => transpose_local(node, rule, i, d, shape, dtype),
    }
}

// For a primitive with an existing differentiable adjoint, transpose only
// that local linear map. No global Jacobian or full reverse sweep is needed.
fn transpose_local(
    node: &Node,
    rule: &VjpRule,
    i: usize,
    d: &Tensor,
    shape: &Shape,
    dtype: DType,
) -> Result<Tensor> {
    let seed = Tensor::zeros(shape, dtype, d.device())?;
    if seed.elem_count() == 0 || d.elem_count() == 0 {
        return Ok(seed);
    }
    if mode::active().id == 0 {
        let (_, pb) = vjp(|s| rules::apply_with(node, rule, i, s, true), &seed)?;
        if pb.output.root.is_some() {
            return pb.apply(d);
        }
    }
    // A nested transform must retain both dependencies of the contraction.
    // A terminal second-order rule may also produce a detached numeric row.
    // Contract exact rows individually, never interpreting detachment as zero.
    match dtype {
        DType::F32 => rows::<f32>(node, rule, i, d, shape),
        DType::F64 => rows::<f64>(node, rule, i, d, shape),
        _ => Err(Error::UnsupportedDTypeForOp { op: "jvp", dtype }),
    }
}

fn rows<T: crate::WithDType + crate::cpu_backend::math::FloatElement>(
    node: &Node,
    rule: &VjpRule,
    i: usize,
    d: &Tensor,
    shape: &Shape,
) -> Result<Tensor> {
    let n = shape.elem_count();
    let flat = d.flatten_all()?;
    let row = |index| -> Result<Tensor> {
        let seed = Tensor::from_exact_iter(
            (0..n).map(|k| T::from_f64(if k == index { 1. } else { 0. })),
            shape,
            &Device::Cpu,
        )?;
        let gradient = rules::apply_with(node, rule, i, &seed, true)?;
        gradient.flatten_all()?.dot(&flat)
    };
    if mode::active().id != 0 {
        let values = (0..n).map(row).collect::<Result<Vec<_>>>()?;
        let result = Tensor::stack(&values.iter().collect::<Vec<_>>(), 0)?.reshape(shape)?;
        return rules::cast(&result, T::DTYPE);
    }
    Tensor::from_exact_try_iter(
        (0..n).map(|index| {
            let dot = row(index)?;
            match dot.dtype() {
                DType::F64 => Ok(T::from_f64(dot.to_scalar::<f64>()?)),
                DType::F32 => Ok(T::from_f64(f64::from(dot.to_scalar::<f32>()?))),
                other => Err(Error::UnsupportedDTypeForOp {
                    op: "jvp",
                    dtype: other,
                }),
            }
        }),
        shape,
        d.device(),
    )
}
