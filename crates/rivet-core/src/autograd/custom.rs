//! User-provided linear maps at a primal point. A multi-output invocation
//! shares one reverse node, so even repeated outputs call backward only once.
use super::{
    AutogradError, AutogradErrorKind, GradModeGuard, LinearMap, VjpRule, checkpoint, graph::Node,
    is_grad_enabled, linearize_many, mode,
};
use crate::{DType, Device, Error, Result, Shape, Tensor};
use std::{fmt, sync::Arc};

/// A reverse rule with typed, immutable residuals. Save only inputs or
/// intermediates, never the graph that consumes this operation's results.
pub trait CustomVjp: Send + Sync + 'static {
    type Saved: Send + Sync + 'static;
    fn forward(&self, inputs: &[Tensor]) -> Result<(Vec<Tensor>, Self::Saved)>;
    /// One entry per input. None denotes the exact zero cotangent and is
    /// mandatory for integer operands, which have no tangent space.
    fn backward(&self, saved: &Self::Saved, seeds: &[Tensor]) -> Result<Vec<Option<Tensor>>>;
    /// A true declaration requires differentiable operations in backward.
    fn supports_higher_order(&self) -> bool {
        false
    }
    /// Logical saved tensor bytes for graph diagnostics, if known.
    fn saved_bytes(&self, _saved: &Self::Saved) -> usize {
        0
    }
}

/// A forward rule, linear and differentiable in its tangent arguments.
/// The directions are ordered by floating input position, skipping integer
/// arguments. Reverse mode transposes a verified homogeneous linear program.
pub trait CustomJvp: Send + Sync + 'static {
    fn forward(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>>;
    /// Implement this method or jvp_symbolic. All output positions are checked.
    fn jvp(&self, _primals: &[Tensor], _directions: &[Tensor]) -> Result<Vec<Tensor>> {
        Err(Error::InvalidArgument {
            op: "custom_jvp",
            reason: "missing tangent rule",
        })
    }
    /// Return typed floating zero markers instead of materializing dense zeros.
    /// Integer input positions are skipped in the direction list, as in jvp.
    fn jvp_symbolic(
        &self,
        primals: &[Tensor],
        directions: &[Tensor],
    ) -> Result<Vec<super::Tangent>> {
        Ok(self
            .jvp(primals, directions)?
            .into_iter()
            .map(super::Tangent::Value)
            .collect())
    }
}

#[derive(Clone)]
struct Signature {
    shape: Shape,
    dtype: DType,
    device: Device,
}

impl Signature {
    fn of(t: &Tensor) -> Self {
        Self {
            shape: t.shape().clone(),
            dtype: t.dtype(),
            device: t.device().clone(),
        }
    }
    fn zeros(&self) -> Result<Tensor> {
        Tensor::zeros((), self.dtype, &self.device)?.broadcast_as(&self.shape)
    }
    fn validate(&self, t: &Tensor, index: usize, op: &'static str) -> Result<()> {
        if self.shape != *t.shape()
            || self.dtype != t.dtype()
            || !self.device.same_device(t.device())
        {
            return Err(mismatch(
                op,
                self.dtype,
                format!(
                    "position {index} expected {:?} {} on {:?}, got {:?} {} on {:?}",
                    self.shape.dims(),
                    self.dtype.name(),
                    self.device,
                    t.dims(),
                    t.dtype().name(),
                    t.device()
                ),
            ));
        }
        Ok(())
    }
}

fn mismatch(op: &'static str, dtype: DType, reason: String) -> Error {
    Error::Autograd(AutogradError {
        op,
        dtype,
        kind: AutogradErrorKind::SeedMismatch,
        reason: reason.into(),
    })
}

fn validate(op: &'static str, values: &[Tensor], inputs: bool) -> Result<()> {
    let first = values.first().ok_or(Error::InvalidArgument {
        op,
        reason: "expected at least one Tensor",
    })?;
    for (i, t) in values.iter().enumerate() {
        if !(matches!(t.dtype(), DType::F32 | DType::F64) || inputs && t.dtype().is_int())
            || !t.device().same_device(first.device())
        {
            return Err(Error::Autograd(AutogradError {
                op,
                dtype: t.dtype(),
                kind: AutogradErrorKind::BackwardUnsupported,
                reason: format!(
                    "position {i} with shape {:?} requires float32 or float64 on {:?}",
                    t.dims(),
                    first.device()
                )
                .into(),
            }));
        }
    }
    Ok(())
}

// A nested reverse can depend on the enclosing argument, but must never
// retain its own temporary graph through a saved input.
fn primals(inputs: &[Tensor], higher: bool) -> Vec<Tensor> {
    let parent = inputs
        .iter()
        .filter_map(Tensor::history)
        .max_by_key(|n| n.layer.depth)
        .map(|n| &n.layer.outer);
    inputs
        .iter()
        .map(|x| {
            if !x.requires_grad() {
                x.clone()
            } else if higher && let Some(parent) = parent {
                x.with_history(Node::project(&x.history().cloned(), parent))
            } else {
                x.detach()
            }
        })
        .collect()
}

fn clean(t: Tensor) -> Result<Tensor> {
    if let Some(node) = t.history() {
        if node.layer.id.is_eager() {
            return Ok(t.detach());
        }
        if !mode::active().contains(&node.layer) {
            return Err(super::higher_order("custom derivative", t.dtype()));
        }
    }
    Ok(t)
}

type Map = dyn Fn(&[Tensor], &[Signature]) -> Result<Vec<Tensor>> + Send + Sync;

enum Direction {
    Reverse { map: Box<Map>, higher: bool },
    Forward(Box<Map>),
}

struct Invocation {
    inputs: Vec<Signature>,
    outputs: Vec<Signature>,
    direction: Direction,
    bytes: usize,
}

enum Kind {
    Implicit(super::implicit::ImplicitRule),
    Call(Invocation),
    Output {
        offset: usize,
        total: usize,
        spec: Signature,
    },
    Cast {
        from: DType,
        to: DType,
    },
}

#[derive(Clone)]
pub(crate) struct CustomRule(Arc<Kind>);

impl fmt::Debug for CustomRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(self.op_name())
            .field("saved_bytes", &self.snapshot_bytes())
            .finish()
    }
}

fn cast(t: &Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == dtype {
        return Ok(t.clone());
    }
    t.detach().to_dtype(dtype)?.record([t], || {
        Ok(CustomRule::new_rule(Kind::Cast {
            from: t.dtype(),
            to: dtype,
        }))
    })
}

fn segment(flat: &Tensor, offset: usize, spec: &Signature) -> Result<Tensor> {
    let part = flat
        .narrow(0, offset, spec.shape.elem_count())?
        .reshape(&spec.shape)?;
    cast(&part, spec.dtype)
}

fn pack(mut values: Vec<Tensor>) -> Result<Tensor> {
    if values.len() == 1 {
        return Ok(values.pop().expect("one output"));
    }
    let parts = values
        .iter()
        .map(|x| cast(x, DType::F64)?.flatten_all())
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
}

// Both automatic transposition boundaries use the same proof. A local
// trace provides the graph; no reverse formula is inferred from samples.
fn verified_rule(
    op: &'static str,
    inputs: &[Signature],
    evaluate: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<LinearMap> {
    let zero = inputs
        .iter()
        .map(Signature::zeros)
        .collect::<Result<Vec<_>>>()?;
    let _local = mode::local_reverse();
    let (values, trace) = linearize_many(
        |slots| {
            let values = checkpoint::with_operands(slots, || evaluate(slots))?;
            // A fully detached result has no reachable steps for the plan to
            // inspect. Check the owner while even such a trace is still live.
            if mode::active().has_opaque_use() {
                return Err(mismatch(
                    op,
                    inputs[0].dtype,
                    "detached or opaque direction or seed".into(),
                ));
            }
            Ok(values)
        },
        &zero,
    )?;
    for (i, t) in values.iter().enumerate() {
        let value = t.with_history(None);
        if !value.all_close(&value.zeros_like()?, 0., 0., false)? {
            return Err(mismatch(
                op,
                t.dtype(),
                format!("output {i} must map zero to zero"),
            ));
        }
    }
    trace.check_custom_linear().map_err(|e| {
        mismatch(
            op,
            inputs[0].dtype,
            format!("nonlinear direction or seed: {e}"),
        )
    })?;
    trace.verified()
}

impl CustomRule {
    pub(super) fn implicit(rule: super::implicit::ImplicitRule) -> VjpRule {
        Self::new_rule(Kind::Implicit(rule))
    }

    fn new_rule(kind: Kind) -> VjpRule {
        VjpRule::Custom(Self(Arc::new(kind)))
    }

    pub(super) fn transposes_for_jvp(&self) -> bool {
        matches!(
            self.0.as_ref(),
            Kind::Call(Invocation {
                direction: Direction::Reverse { .. },
                ..
            })
        )
    }

    // Pure linear adapters need only the supplied cotangent. User
    // callbacks and implicit solves can hold detached forward residuals.
    pub(super) fn needs_primals(&self) -> bool {
        matches!(self.0.as_ref(), Kind::Call(_) | Kind::Implicit(_))
    }

    pub(super) fn op_name(&self) -> &'static str {
        match self.0.as_ref() {
            Kind::Implicit(rule) => rule.op,
            Kind::Call(call) => match call.direction {
                Direction::Reverse { .. } => "custom_vjp",
                Direction::Forward(_) => "custom_jvp",
            },
            Kind::Output { .. } => "custom_output",
            Kind::Cast { .. } => "custom_cast",
        }
    }
    pub(super) fn snapshot_bytes(&self) -> usize {
        match self.0.as_ref() {
            Kind::Implicit(rule) => rule.jacobian.residual_bytes(),
            Kind::Call(call) => call.bytes,
            _ => 0,
        }
    }

    pub(super) fn apply(&self, grad: &Tensor) -> Result<Vec<Tensor>> {
        match self.0.as_ref() {
            Kind::Implicit(rule) => Ok(vec![rule.apply(grad, true)?]),
            Kind::Cast { from, .. } => Ok(vec![cast(grad, *from)?]),
            Kind::Output {
                offset,
                total,
                spec,
            } => {
                let flat = cast(grad, DType::F64)?.flatten_all()?;
                Ok(vec![flat.pad_with_zeros(
                    0,
                    *offset,
                    total - offset - spec.shape.elem_count(),
                )?])
            }
            Kind::Call(call) => {
                let mut offset = 0;
                let seeds = if call.outputs.len() == 1 {
                    vec![grad.clone()]
                } else {
                    call.outputs
                        .iter()
                        .map(|spec| {
                            let value = segment(grad, offset, spec)?;
                            offset += spec.shape.elem_count();
                            Ok(value)
                        })
                        .collect::<Result<Vec<_>>>()?
                };
                match &call.direction {
                    Direction::Reverse { map, higher } => {
                        if !higher && !mode::active().id.is_eager() {
                            return Err(unsupported(grad.dtype()));
                        }
                        map(&seeds, &call.inputs)
                    }
                    Direction::Forward(map) => {
                        verified_rule("custom_jvp", &call.inputs, |d| map(d, &call.outputs))?
                            .transpose()?
                            .apply(&seeds)
                    }
                }
            }
        }
    }

    pub(super) fn push(&self, directions: &[Option<&Tensor>]) -> Result<Tensor> {
        match self.0.as_ref() {
            Kind::Implicit(rule) => rule.apply(directions[0].expect("live direction"), false),
            Kind::Cast { to, .. } => cast(directions[0].expect("live direction"), *to),
            Kind::Output { offset, spec, .. } => {
                segment(directions[0].expect("live direction"), *offset, spec)
            }
            Kind::Call(call) => {
                let tangents = call
                    .inputs
                    .iter()
                    .zip(directions)
                    .map(|(meta, d)| match d {
                        Some(t) => Ok((*t).clone()),
                        None => meta.zeros(),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let results = match &call.direction {
                    Direction::Reverse { map, higher: true } => {
                        verified_rule("custom_vjp", &call.outputs, |s| map(s, &call.inputs))?
                            .transpose()?
                            .apply(&tangents)?
                    }
                    Direction::Reverse { higher: false, .. } => {
                        return Err(unsupported(call.inputs[0].dtype));
                    }
                    Direction::Forward(map) => {
                        verified_rule("custom_jvp", &call.inputs, |d| map(d, &call.outputs))?
                            .apply(&tangents)?
                    }
                };
                pack(results)
            }
        }
    }
}

fn unsupported(dtype: DType) -> Error {
    Error::Autograd(AutogradError {
        op: "custom_vjp",
        dtype,
        kind: AutogradErrorKind::HigherOrderUnsupported,
        reason: "forward and higher-order differentiation require supports_higher_order=true"
            .into(),
    })
}

fn record(
    inputs: &[Tensor],
    mut outputs: Vec<Tensor>,
    direction: Direction,
    bytes: usize,
) -> Result<Vec<Tensor>> {
    // Integer operands are callback parameters, never graph edges.
    let active = inputs
        .iter()
        .filter(|x| !x.dtype().is_int())
        .collect::<Vec<_>>();
    let call = Invocation {
        inputs: active.iter().copied().map(Signature::of).collect(),
        outputs: outputs.iter().map(Signature::of).collect(),
        direction,
        bytes,
    };
    let attach = |value: Tensor| {
        value.record_inputs(active.iter().copied().map(Some), |_| {
            Ok(CustomRule::new_rule(Kind::Call(call)))
        })
    };
    if outputs.len() == 1 {
        return Ok(vec![attach(outputs.pop().expect("one output").detach())?]);
    }
    // A shared, zero-stride virtual root carries no primal payload. Its
    // cotangent concatenates all logical output seeds in F64, losslessly
    // accommodating F32 leaves. Unused outputs get zero-filled segments.
    let total = outputs.iter().try_fold(0usize, |n, t| {
        n.checked_add(t.elem_count())
            .ok_or(Error::ShapeElementCountOverflow)
    })?;
    let root = attach(Tensor::full(0f64, (), inputs[0].device())?.broadcast_as(total)?)?;
    let mut offset = 0;
    outputs
        .into_iter()
        .map(|y| {
            let spec = Signature::of(&y);
            let out = y.detach().record([&root], || {
                Ok(CustomRule::new_rule(Kind::Output {
                    offset,
                    total,
                    spec,
                }))
            })?;
            offset += y.elem_count();
            Ok(out)
        })
        .collect()
}

/// Apply a reverse rule. A callback receives all seeds in output order,
/// including zeros for disconnected results, once per reverse traversal.
pub fn custom_vjp<R: CustomVjp>(rule: R, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
    validate("custom_vjp", inputs, true)?;
    checkpoint::check_capture(inputs.iter())?;
    let tracked = is_grad_enabled() && inputs.iter().any(Tensor::requires_grad);
    let higher = rule.supports_higher_order();
    let args = primals(inputs, tracked && higher);
    let (outputs, saved) = {
        // A constant differentiation point can still have a residual
        // constructed from a captured outer variable.
        let nested = inputs
            .iter()
            .filter_map(Tensor::history)
            .any(|n| !n.layer.parent.is_eager());
        let _record = GradModeGuard::new(tracked && higher && nested);
        checkpoint::with_operands(&args, || {
            let (outputs, saved) = rule.forward(&args)?;
            checkpoint::check_capture(outputs.iter())?;
            Ok::<_, Error>((outputs, saved))
        })?
    };
    validate("custom_vjp", &outputs, false)?;
    if !tracked {
        return Ok(outputs
            .into_iter()
            .map(|t| if t.requires_grad() { t.detach() } else { t })
            .collect());
    }
    let bytes = rule.saved_bytes(&saved);
    let dtypes = inputs.iter().map(Tensor::dtype).collect::<Vec<_>>();
    let map = move |seeds: &[Tensor], expected: &[Signature]| {
        let values = rule.backward(&saved, seeds)?;
        if values.len() != dtypes.len() {
            return Err(mismatch(
                "custom_vjp",
                expected[0].dtype,
                format!(
                    "expected {} input gradients, got {}",
                    dtypes.len(),
                    values.len()
                ),
            ));
        }
        let mut gradients = Vec::with_capacity(expected.len());
        for (i, (dtype, entry)) in dtypes.iter().zip(values).enumerate() {
            if dtype.is_int() {
                if entry.is_some() {
                    return Err(mismatch(
                        "custom_vjp",
                        *dtype,
                        format!("position {i} has no tangent space and requires None"),
                    ));
                }
                continue;
            }
            let spec = &expected[gradients.len()];
            gradients.push(match entry {
                None => spec.zeros()?,
                Some(t) => {
                    spec.validate(&t, i, "custom_vjp")?;
                    clean(t)?
                }
            });
        }
        Ok(gradients)
    };
    record(
        inputs,
        outputs,
        Direction::Reverse {
            map: Box::new(map),
            higher,
        },
        bytes,
    )
}

fn checked_jvp<R: CustomJvp>(
    rule: &R,
    x: &[Tensor],
    d: &[Tensor],
    expected: &[Signature],
) -> Result<Vec<Tensor>> {
    let result = rule.jvp_symbolic(x, d)?;
    if result.len() != expected.len() {
        return Err(mismatch(
            "custom_jvp",
            expected[0].dtype,
            format!(
                "expected {} output tangents, got {}",
                expected.len(),
                result.len()
            ),
        ));
    }
    result
        .into_iter()
        .enumerate()
        .map(|(i, t)| match t {
            super::Tangent::Zero => expected[i].zeros(),
            super::Tangent::Value(t) => {
                expected[i].validate(&t, i, "custom_jvp")?;
                clean(t)
            }
            _ => Err(mismatch(
                "custom_jvp",
                expected[i].dtype,
                format!("position {i} requires a Tensor or Zero tangent"),
            )),
        })
        .collect()
}

// Retain the two callback consistency probes in addition to structural
// verification. They also catch callbacks that branch on recording mode.
fn check_linear<R: CustomJvp>(rule: &R, args: &[Tensor], outputs: &[Signature]) -> Result<()> {
    let x = args
        .iter()
        .map(|t| t.with_history(None))
        .collect::<Vec<_>>();
    let floating = x.iter().filter(|x| !x.dtype().is_int()).collect::<Vec<_>>();
    let inputs = floating
        .iter()
        .copied()
        .map(Signature::of)
        .collect::<Vec<_>>();
    let probes = floating
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            let it = (0..t.elem_count()).map(|j| (((i * 7 + j * 3) % 13) as f64 - 5.5) * 0.125);
            Tensor::from_exact_iter(it, t.shape(), t.device())?.to_dtype(t.dtype())
        })
        .collect::<Result<Vec<_>>>()?;
    let evaluate = |d: &[Tensor]| checked_jvp(rule, &x, d, outputs);
    let predicted = verified_rule("custom_jvp", &inputs, evaluate)?.apply(&probes)?;
    let actual = super::no_grad(|| evaluate(&probes))?;
    // A one-sided nonlinearity can agree with the derivative on a single
    // probe. Also require odd symmetry on the opposite direction.
    let opposite = probes.iter().map(Tensor::neg).collect::<Result<Vec<_>>>()?;
    let reversed = super::no_grad(|| evaluate(&opposite))?;
    for (i, (expected, got)) in predicted.iter().zip(actual).enumerate() {
        let tol = if got.dtype() == DType::F32 {
            2e-5
        } else {
            1e-10
        };
        if !got.all_close(expected, tol, tol, false)?
            || !reversed[i].all_close(&expected.neg()?, tol, tol, false)?
        {
            return Err(mismatch(
                "custom_jvp",
                got.dtype(),
                format!(
                    "output {i} with shape {:?} must be differentiable and linear in tangents",
                    got.dims()
                ),
            ));
        }
    }
    Ok(())
}

/// Register a forward rule at this primal point. The tangent callback must
/// be pure. A zero and linearity probe runs on each tracked invocation.
pub fn custom_jvp<R: CustomJvp>(rule: R, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
    validate("custom_jvp", inputs, true)?;
    checkpoint::check_capture(inputs.iter())?;
    let args = primals(inputs, true);
    let outputs = checkpoint::with_operands(&args, || {
        let outputs = super::no_grad(|| rule.forward(&args))?;
        checkpoint::check_capture(outputs.iter())?;
        Ok::<_, Error>(outputs)
    })?;
    validate("custom_jvp", &outputs, false)?;
    if !is_grad_enabled() || !inputs.iter().any(Tensor::requires_grad) {
        return Ok(outputs
            .into_iter()
            .map(|t| if t.requires_grad() { t.detach() } else { t })
            .collect());
    }
    let expected = outputs.iter().map(Signature::of).collect::<Vec<_>>();
    check_linear(&rule, &args, &expected)?;
    let bytes = args
        .iter()
        .map(Tensor::logical_bytes)
        .fold(0usize, usize::saturating_add);
    let map = move |directions: &[Tensor], expected: &[Signature]| {
        checked_jvp(&rule, &args, directions, expected)
    };
    record(inputs, outputs, Direction::Forward(Box::new(map)), bytes)
}

// An SSA custom operation has already been checked. Reuse the same
// invocation and projection protocol as a user-defined eager callback.
pub(super) fn staged(
    inputs: &[Tensor],
    value: &Tensor,
    reverse: bool,
    higher: bool,
    evaluate: impl Fn(&[Tensor], &[Tensor]) -> Result<Vec<Tensor>> + Send + Sync + 'static,
) -> Result<Tensor> {
    if !is_grad_enabled() || !inputs.iter().any(Tensor::requires_grad) {
        return Ok(value.with_history(None));
    }
    let x = primals(inputs, higher);
    let bytes = x
        .iter()
        .map(Tensor::logical_bytes)
        .fold(0usize, usize::saturating_add);
    let map: Box<Map> = Box::new(move |d, _| evaluate(&x, d));
    let direction = if reverse {
        Direction::Reverse { map, higher }
    } else {
        Direction::Forward(map)
    };
    Ok(record(inputs, vec![value.clone()], direction, bytes)?.remove(0))
}

/// Checked forms of the private packing nodes and a single rule call.
/// Freezing evaluates the derivative rule once and drops the callback.
pub(super) enum FrozenRule {
    Map(LinearMap),
    Segment {
        offset: usize,
        total: usize,
        shape: Shape,
        dtype: DType,
    },
    Cast(DType, DType),
}

impl CustomRule {
    pub(super) fn freeze(&self) -> Result<FrozenRule> {
        Ok(match self.0.as_ref() {
            Kind::Call(call) => FrozenRule::Map(match &call.direction {
                Direction::Forward(map) => {
                    verified_rule("custom_jvp", &call.inputs, |ds| map(ds, &call.outputs))?
                }
                Direction::Reverse { map, higher: true } => {
                    verified_rule("custom_vjp", &call.outputs, |gs| map(gs, &call.inputs))?
                        .transpose()?
                }
                Direction::Reverse { higher: false, .. } => {
                    return Err(unsupported(call.inputs[0].dtype));
                }
            }),
            Kind::Output {
                offset,
                total,
                spec,
            } => FrozenRule::Segment {
                offset: *offset,
                total: *total,
                shape: spec.shape.clone(),
                dtype: spec.dtype,
            },
            Kind::Cast { from, to } => FrozenRule::Cast(*from, *to),
            Kind::Implicit(rule) => {
                return Err(Error::InvalidArgument {
                    op: rule.op,
                    reason: "implicit solver callbacks cannot be frozen",
                });
            }
        })
    }
}
