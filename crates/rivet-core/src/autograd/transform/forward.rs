//! A fixed linearization propagates tangent values in primal topological
//! order. Neither the callback nor its mutable environment is retained.
use super::{Target, TransformError, core_error, trace_many};
use crate::autograd::engine::plan::{self, BackwardPlan, SKIP};
use crate::autograd::graph::{Node, NodeKind, ProductOp, VjpRule};
use crate::autograd::{self, ActivationRule, ShapeRule, mode, rules};
use crate::{DType, Error, Result, Shape, Tensor};
use std::sync::Arc;

mod symbolic;
pub use symbolic::{
    SymbolicLinearization, Tangent, jvp_symbolic_many, linearize_symbolic_many,
    try_linearize_symbolic_many,
};

/// Work performed by one tangent sweep, excluding any nested sweeps.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct JvpStats {
    /// Direct rule calls. A joint rule counts once for all its inputs.
    pub direct: usize,
    /// Local transpositions attempted, in execution order.
    pub local_transposes: Vec<&'static str>,
    /// Number of explicit basis rows. Built-in rules require none.
    pub basis_rows: usize,
}

/// Reusable linear function at fixed primals. Outputs follow callback order.
pub struct Linearization {
    parent: mode::TraceId,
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
    build::<false, _, _>(f, inputs)
}

fn build<const SYMBOLIC: bool, F, E>(
    f: F,
    inputs: &[Tensor],
) -> std::result::Result<(Vec<Tensor>, Linearization), TransformError<E>>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    let (values, mut trace) = trace_many::<SYMBOLIC, _, _>(f, inputs, true)?;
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
        parent: trace.parent,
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
    linear.check_linear()?;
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
    linear.check_linear()?;
    Ok(move |seeds: &[Tensor]| linear.transpose(seeds))
}

impl Linearization {
    /// Validate a callable supplied as a linear function. Constants are
    /// allowed as factors, never as offsets or disconnected outputs.
    pub fn check_linear(&self) -> Result<()> {
        self.check_linear_paths(false)
    }

    // Custom callbacks are traced at zero, with an independent check that
    // every output is exactly zero. This additionally admits zero outputs
    // and scalar affine kernels whose tape retains only the multiplier.
    pub(in crate::autograd) fn check_custom_linear(&self) -> Result<()> {
        self.check_linear_paths(true)
    }

    fn check_linear_paths(&self, zero_checked: bool) -> Result<()> {
        use autograd::{ArithmeticRule, TapeFragment};
        let mut cursor = 0;
        let reject = |op: &'static str, index: usize| {
            let reason = format!(
                "linear_transpose > {op} at instruction {index}: expected a homogeneous linear rule; use linearize at an explicit point for a nonlinear function"
            );
            Error::Autograd(autograd::AutogradError {
                kind: autograd::AutogradErrorKind::InvalidProgram,
                op,
                dtype: self.diagnostic_dtype(),
                reason: reason.into(),
            })
        };
        for (index, step) in self.plan.steps.iter().enumerate() {
            if step.node.layer.has_opaque_use() {
                return Err(reject("opaque input use", index));
            }
            let NodeKind::Op { inputs, rule } = &step.node.kind else {
                continue;
            };
            let edges = &self.plan.parents[cursor..cursor + inputs.len()];
            cursor += inputs.len();
            let live = edges.iter().filter(|&&p| p != SKIP).count();
            let VjpRule::Linearized(trace) = rule else {
                return Err(reject(step.node.op_name(), index));
            };
            let linear = match &trace.0 {
                VjpRule::Direct(TapeFragment::IndexedAdd { .. }) => live == 2 || zero_checked,
                VjpRule::Direct(TapeFragment::Add | TapeFragment::Sub)
                | VjpRule::Arithmetic(ArithmeticRule::Sub) => live == 2,
                VjpRule::Direct(TapeFragment::Product { .. }) | VjpRule::Product { .. } => {
                    live == 1
                }
                VjpRule::Direct(_) | VjpRule::Arithmetic(ArithmeticRule::Neg) => true,
                VjpRule::Scale(_) => zero_checked,
                VjpRule::Arithmetic(ArithmeticRule::Div { .. }) => {
                    zero_checked && live == 1 && edges[0] != SKIP
                }
                VjpRule::Shape(_) => live == edges.len(),
                _ => false,
            };
            if !linear {
                return Err(reject(step.node.op_name(), index));
            }
        }
        if !zero_checked && self.plan.roots.contains(&SKIP) {
            return Err(reject("return", self.plan.steps.len()));
        }
        Ok(())
    }

    /// Transpose the checked linear map at the original evaluation point.
    pub fn transposed(&self) -> Result<autograd::LinearMap> {
        self.verified()?.transpose()
    }

    pub fn apply_once(self, directions: &[Tensor]) -> Result<Vec<Tensor>> {
        self.apply(directions)
    }

    /// Reason a dense basis sweep needs the per-direction interpreter.
    pub fn batch_restriction(&self) -> Option<String> {
        autograd::ir::linear::batch_restriction(&self.plan)
    }

    /// Freeze the live tape into a reusable, structurally verified linear map.
    pub fn verified(&self) -> Result<autograd::LinearMap> {
        if !mode::active().contains_id(self.parent) {
            return Err(autograd::higher_order("linearize", self.diagnostic_dtype()));
        }
        let inputs = self
            .inputs
            .iter()
            .map(|t| (t.id, t.spec()))
            .collect::<Vec<_>>();
        let outputs = self.output_specs();
        autograd::ir::linear::freeze_tape(&self.plan, &inputs, &outputs)
    }

    /// Expected directions, in argument leaf order.
    pub fn input_specs(&self) -> Vec<autograd::TensorSpec> {
        self.inputs.iter().map(Target::spec).collect()
    }
    /// Expected transpose seeds, in result leaf order.
    pub fn output_specs(&self) -> Vec<autograd::TensorSpec> {
        self.outputs.iter().map(autograd::Output::spec).collect()
    }
    fn diagnostic_dtype(&self) -> DType {
        self.outputs.first().map_or_else(
            || self.inputs.first().map_or(DType::F32, |i| i.dtype),
            |o| o.dtype,
        )
    }

    /// Traverse this exact linearization in reverse, sharing its primal
    /// residuals and topology with every forward sweep.
    pub fn transpose(&self, seeds: &[Tensor]) -> Result<Vec<Tensor>> {
        const OP: &str = "linear_transpose";
        let active = mode::active();
        if !active.contains_id(self.parent) {
            return Err(autograd::higher_order(OP, self.diagnostic_dtype()));
        }
        if seeds.len() != self.outputs.len() {
            return Err(Error::InvalidArgument {
                op: OP,
                reason: "expected one cotangent per output",
            });
        }
        let _precision = autograd::AutocastGuard::new(None);
        let _reverse = mode::reverse(OP, self.diagnostic_dtype(), active.id)?;
        let _recording = mode::GradModeGuard::new(!active.id.is_eager());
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
        self.sweep(directions, None)
    }

    /// Return the tangent values with per-invocation dispatch diagnostics.
    pub fn apply_with_stats(&self, directions: &[Tensor]) -> Result<(Vec<Tensor>, JvpStats)> {
        let mut stats = JvpStats::default();
        let values = self.sweep(directions, Some(&mut stats))?;
        Ok((values, stats))
    }

    fn sweep(&self, directions: &[Tensor], stats: Option<&mut JvpStats>) -> Result<Vec<Tensor>> {
        self.sweep_with(
            directions.len(),
            |i| Some(&directions[i]),
            stats,
            |output, value| match value {
                Some(v) => Ok(v),
                None => Tensor::zeros(&output.shape, output.dtype, &output.device),
            },
        )
    }

    fn sweep_with<'a, V>(
        &self,
        count: usize,
        direction: impl Fn(usize) -> Option<&'a Tensor>,
        mut stats: Option<&mut JvpStats>,
        finish: impl Fn(&autograd::Output, Option<Tensor>) -> Result<V>,
    ) -> Result<Vec<V>> {
        let _precision = autograd::AutocastGuard::new(None);
        let active = mode::active();
        if !active.contains_id(self.parent) {
            return Err(autograd::higher_order("linearize", self.diagnostic_dtype()));
        }
        if self.inputs.len() != count {
            return Err(Error::InvalidArgument {
                op: "jvp",
                reason: "expected one direction per input",
            });
        }
        for (i, input) in self.inputs.iter().enumerate() {
            let Some(d) = direction(i) else { continue };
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
        let _recording = mode::GradModeGuard::new(!active.id.is_eager());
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
                    let Some(d) = direction(i) else {
                        slots.push(None);
                        continue;
                    };
                    if d.history().is_some_and(|n| n.layer.id.is_eager()) {
                        d.detach()
                    } else {
                        d.clone()
                    }
                }
                NodeKind::Op { inputs, rule } => {
                    let edges = &self.plan.parents[cursor..cursor + inputs.len()];
                    cursor += inputs.len();
                    let VjpRule::Linearized(trace) = rule else {
                        return Err(autograd::higher_order("jvp", self.diagnostic_dtype()));
                    };
                    let (rule, shape, dtype) = &**trace;
                    if rule.custom().is_some()
                        || rule.compiled().is_some()
                        || matches!(
                            rule,
                            VjpRule::Shape(ShapeRule::Stack(_) | ShapeRule::Cat(..))
                                | VjpRule::Padding(autograd::PaddingRule::Batch { .. })
                        )
                    {
                        if edges
                            .iter()
                            .all(|&slot| slot == SKIP || slots[slot].is_none())
                        {
                            slots.push(None);
                            continue;
                        }
                        if let Some(report) = stats.as_deref_mut() {
                            if rule.custom().is_some_and(|c| c.transposes_for_jvp()) {
                                report.local_transposes.push(node.op_name());
                            } else {
                                report.direct += 1;
                            }
                        }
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
                        let output = if let Some(custom) = rule.custom() {
                            custom.push(&directions)?
                        } else if let VjpRule::Compiled(r) = rule {
                            r.push(node, &directions)?
                        } else if let VjpRule::Padding(r) = rule {
                            r.push_batch(&directions, shape)?
                        } else {
                            join(rule, shape, &directions)?
                        };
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
                        let Some(d) = slots[slot].as_ref() else {
                            continue;
                        };
                        if let Some(report) = stats.as_deref_mut() {
                            report.direct += 1;
                        }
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
                    let Some(value) = sum else {
                        slots.push(None);
                        continue;
                    };
                    value
                }
            };
            slots.push(Some(tangent));
        }
        self.plan
            .roots
            .iter()
            .zip(&self.outputs)
            .map(|(&slot, t)| {
                finish(
                    t,
                    if slot == SKIP {
                        None
                    } else {
                        slots[slot].clone()
                    },
                )
            })
            .collect()
    }
}

// Reconstruct the joined tangent once, regardless of how many positions
// are active. Missing inputs are scalar-zero broadcasts.
fn join(rule: &VjpRule, shape: &Shape, directions: &[Option<&Tensor>]) -> Result<Tensor> {
    let (dim, ranges) = match rule {
        VjpRule::Shape(ShapeRule::Cat(dim, ranges)) => (*dim, Some(ranges)),
        VjpRule::Shape(ShapeRule::Stack(dim)) => (*dim, None),
        _ => unreachable!(),
    };
    let live = directions.iter().flatten().next().expect("active join");
    let mut zeros = Vec::new();
    if directions.iter().any(Option::is_none) {
        let zero = Tensor::zeros((), live.dtype(), live.device())?;
        for (i, d) in directions.iter().enumerate() {
            if d.is_none() {
                let mut dims = shape.dims().to_vec();
                if let Some(ranges) = ranges {
                    dims[dim] = ranges[i].1;
                } else {
                    dims.remove(dim);
                }
                zeros.push(zero.broadcast_as(dims)?);
            }
        }
    }
    let mut missing = zeros.iter();
    let inputs = directions
        .iter()
        .map(|d| d.unwrap_or_else(|| missing.next().expect("zero slot")))
        .collect::<Vec<_>>();
    if ranges.is_some() {
        Tensor::cat(&inputs, dim)
    } else {
        Tensor::stack(&inputs, dim)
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
        Norm(r) => r.push(node, i, d, shape, dtype),
        Extreme(r) => r.push(i, d, shape),
        Ordering(r) => r.push(d),
        Vector(r) => r.push(node, i, d, shape),
        Statistics(stat) => stat.push(node, i, d),
        Direct(tape) => tape.execute(node, i, d, shape, false),
        Product { lhs, rhs, op } => {
            let other = if i == 0 { rhs } else { lhs };
            let other =
                rules::project_input(node, other.as_deref().expect("opposite factor"), 1 - i)?;
            let (a, b) = if i == 0 { (d, &other) } else { (&other, d) };
            match op {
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
        Activation(ActivationRule::LogSoftmax { output, dim }) => {
            let p = rules::project_output(node, output)?.exp()?;
            d.broadcast_sub(&p.mul(d)?.sum_keepdim(*dim)?)
        }
        Activation(ActivationRule::LogSumExp { input, dim }) => {
            let p = rules::project_input(node, input, 0)?.softmax(*dim)?;
            p.mul(d)?.sum(*dim)
        }
        Index(r) => r.push(i, d, shape),
        Advanced(r) => r.push(i, d, shape),
        Mask(r) => r.push(i, d, shape),
        Padding(r) => r.push(i, d, shape),
        Spatial(r) => r.push(node, i, d, shape),
        Spectral(r) => r.push(node, i, d, shape),
        Interpolation(r) => r.push(node, i, d, shape),
        Dense(r) => r.push(node, i, d),
        Structured(r) => r.push(node, i, d, shape),
        Affine(r) => r.push(node, i, d, shape),
        Grid(r) => r.push(node, i, d, shape),
        Checkpoint(r) => r.push(node, d),
        Compiled(_)
        | Custom(_)
        | Linearized(_)
        | Shape(ShapeRule::Cat(..) | ShapeRule::Stack(_)) => {
            unreachable!("joint rules and linearization metadata are handled before input dispatch")
        }
    }
}
