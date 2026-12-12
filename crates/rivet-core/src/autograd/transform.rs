//! Positional transforms. Temporary leaf identity isolates each invocation
//! from the caller's gradient slots and any other tensors captured by f.
use super::{AutogradError, AutogradErrorKind, DetachAux, Output, enable_grad, higher_order, mode};
use crate::{DType, Device, Error, Result, Shape, Tensor, TensorId};
use std::collections::HashSet;

mod batched;
pub(super) use batched::Batch;
mod forward;
mod tree;
pub use forward::{
    JvpStats, Linearization, SymbolicLinearization, Tangent, jvp, jvp_many, jvp_symbolic_many,
    linear_transpose, linear_transpose_many, linearize, linearize_many, linearize_symbolic_many,
    try_jvp_many, try_linearize_many, try_linearize_symbolic_many,
};
pub use tree::{StructuredPullback, TensorTree, try_vjp_structured, vjp_structured};

/// Separate a foreign callback failure from a Rivet validation error.
/// Bindings can propagate the original exception with its traceback.
#[derive(Debug, thiserror::Error)]
pub enum TransformError<E> {
    #[error(transparent)]
    Core(#[from] Error),
    #[error("autograd callback failed: {0}")]
    Callback(E),
}

/// Reusable vector-Jacobian product for one evaluated input. The callback
/// is never retained. Each application owns its intermediate gradients.
pub struct Pullback {
    plan: super::engine::PlanCache,
    output: Output,
    target: Target,
}

struct Target {
    id: TensorId,
    shape: Shape,
    dtype: DType,
    device: Device,
}

impl Target {
    fn new(input: &Tensor) -> Self {
        Self {
            id: input.id(),
            shape: input.shape().clone(),
            dtype: input.dtype(),
            device: input.device().clone(),
        }
    }

    fn gradient(&self, grad: Option<Tensor>) -> Result<Tensor> {
        match grad {
            Some(grad) => Ok(grad),
            None => Tensor::zeros(&self.shape, self.dtype, &self.device),
        }
    }
}

impl Pullback {
    /// Expected cotangent leaves in primal result order.
    pub fn seed_specs(&self) -> Vec<super::TensorSpec> {
        vec![self.output.spec()]
    }

    pub fn apply_once(self, seed: &Tensor) -> Result<Tensor> {
        self.apply(seed)
    }
    fn once(self) -> Result<Tensor> {
        let mut table = self.output.reverse(None, Some(&[self.target.id]))?;
        self.target.gradient(table.remove(&self.target.id))
    }

    /// Compute Jᵀ times the supplied cotangent, without accumulating into leaves.
    pub fn apply(&self, seed: &Tensor) -> Result<Tensor> {
        self.run(Some(seed))
    }

    /// Use scalar one as the seed. Only valid for rank-zero outputs.
    pub fn apply_scalar(&self) -> Result<Tensor> {
        self.run(None)
    }

    fn run(&self, seed: Option<&Tensor>) -> Result<Tensor> {
        let mut gradients = super::execute_with_plan(
            std::slice::from_ref(&self.output),
            &[seed],
            super::Destination::Transform(&[self.target.id]),
            "vjp",
            Some(&self.plan),
        )?;
        self.target.gradient(gradients.remove(&self.target.id))
    }
}

/// Run the forward pass with a fallible callback and preserve its error type.
/// Use [`vjp`] for ordinary Rust functions returning [`crate::Result`].
pub fn try_vjp<F, E>(f: F, x: &Tensor) -> std::result::Result<(Tensor, Pullback), TransformError<E>>
where
    F: FnOnce(&Tensor) -> std::result::Result<Tensor, E>,
{
    trace_single(f, x, true)
}

fn trace_single<F, E>(
    f: F,
    x: &Tensor,
    reusable: bool,
) -> std::result::Result<(Tensor, Pullback), TransformError<E>>
where
    F: FnOnce(&Tensor) -> std::result::Result<Tensor, E>,
{
    let layer = mode::next(x.dtype())?;
    let layer = if reusable { layer.forward() } else { layer };
    let input = temporary(x, &layer)?;
    let ((value, ()), output) = forward(|| f(&input).map(|t| (t, ())), layer)?;
    Ok((
        value,
        Pullback {
            plan: Default::default(),
            output,
            target: Target::new(&input),
        },
    ))
}

fn check_input(x: &Tensor, layer: &mode::Layer) -> Result<()> {
    if x.history().is_some_and(|n| !layer.outer.contains(&n.layer)) {
        return Err(higher_order("vjp", x.dtype()));
    }
    Ok(())
}

fn temporary(x: &Tensor, layer: &mode::Layer) -> Result<Tensor> {
    check_input(x, layer)?;
    // Only selected differentiable positions reach this point. Leave
    // unselected half constants in their original storage and dtype.
    if super::precision::promote(x) {
        return super::precision::full(x)?.temporary_leaf("vjp", layer.clone());
    }
    x.temporary_leaf("vjp", layer.clone())
}

fn forward<E, A: DetachAux>(
    f: impl FnOnce() -> std::result::Result<(Tensor, A), E>,
    layer: mode::Layer,
) -> std::result::Result<((Tensor, A), Output), TransformError<E>> {
    let _scope = mode::trace(&layer);
    let (y, aux) = enable_grad(f).map_err(TransformError::Callback)?;
    let (value, output) = project_output(y, &layer)?;
    Ok(((value, aux.detach_aux()), output))
}

// Lift only the enclosing transform's history. The single- and multi-output
// paths deliberately share validation, including escaped temporaries.
fn project_output(y: Tensor, layer: &mode::Layer) -> Result<(Tensor, Output)> {
    if !matches!(y.dtype(), DType::F32 | DType::F64) {
        return Err(Error::Autograd(AutogradError {
            kind: AutogradErrorKind::BackwardUnsupported,
            op: "vjp",
            dtype: y.dtype(),
            reason: "function output must be float32 or float64".into(),
        }));
    }
    // A callback may return a temporary saved by a previous invocation.
    // Its numeric value may be reused only after an explicit detach.
    if y.history().is_some_and(|n| !layer.contains(&n.layer)) {
        return Err(higher_order("vjp", y.dtype()));
    }
    let mut output = Output::new(&y);
    // A function returning only a captured value has a zero derivative.
    // Avoid retaining its unrelated graph for the pullback's lifetime.
    output.parent = layer.parent;
    let outer = super::graph::Node::project(&output.root, &layer.outer);
    output.root = output.root.filter(|root| root.layer.id == layer.id);
    let value = if y.requires_grad() {
        y.with_history(outer)
    } else {
        y
    };
    Ok((value, output))
}

/// Reusable multi-output reverse pass. Each application takes one seed per
/// output, returning one cotangent per input position, including unused ones.
pub struct MultiPullback {
    parent: mode::TraceId,
    plan: super::engine::PlanCache,
    outputs: Vec<Output>,
    targets: Vec<Target>,
    ids: Vec<TensorId>,
}

impl MultiPullback {
    /// Expected cotangent leaves in primal result order.
    pub fn seed_specs(&self) -> Vec<super::TensorSpec> {
        self.outputs.iter().map(Output::spec).collect()
    }

    pub fn apply_once(self, seeds: &[Tensor]) -> Result<Vec<Tensor>> {
        self.apply(seeds)
    }
    /// Compute the sum of the output VJPs in one traversal.
    pub fn apply(&self, seeds: &[Tensor]) -> Result<Vec<Tensor>> {
        match seeds {
            [a] => self.run(&[Some(a)]),
            [a, b] => self.run(&[Some(a), Some(b)]),
            [a, b, c] => self.run(&[Some(a), Some(b), Some(c)]),
            _ => self.run(&seeds.iter().map(Some).collect::<Vec<_>>()),
        }
    }

    /// Implicit unit cotangent for exactly one scalar output.
    pub fn apply_scalar(&self) -> Result<Vec<Tensor>> {
        self.run(&[None])
    }

    /// Transfer a one-input, one-output trace to the original scalar-or-vector
    /// pullback API without evaluating the callback a second time.
    pub fn into_single(mut self) -> Result<Pullback> {
        if self.outputs.len() != 1 || self.targets.len() != 1 {
            return Err(Error::InvalidArgument {
                op: "vjp",
                reason: "a single pullback requires one input and one output",
            });
        }
        Ok(Pullback {
            plan: self.plan,
            output: self.outputs.pop().expect("one output"),
            target: self.targets.pop().expect("one input"),
        })
    }

    fn seed_error(&self, reason: String) -> Error {
        Error::Autograd(AutogradError {
            kind: AutogradErrorKind::SeedMismatch,
            op: "vjp",
            dtype: self.outputs.first().map_or(DType::F32, |o| o.dtype),
            reason: reason.into(),
        })
    }

    fn run(&self, seeds: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
        if seeds.len() != self.outputs.len() {
            return Err(self.seed_error(format!(
                "expected {} output seeds, got {}",
                self.outputs.len(),
                seeds.len()
            )));
        }
        if self.outputs.is_empty() {
            let _guard = mode::reverse(
                "vjp",
                self.targets.first().map_or(DType::F32, |t| t.dtype),
                self.parent,
            )?;
            return self
                .targets
                .iter()
                .map(|t| Tensor::zeros((), t.dtype, &t.device)?.broadcast_as(&t.shape))
                .collect();
        }
        let mut table = super::execute_with_plan(
            &self.outputs,
            seeds,
            super::Destination::Transform(&self.ids),
            "vjp",
            Some(&self.plan),
        )?;
        self.targets
            .iter()
            .map(|target| target.gradient(table.remove(&target.id)))
            .collect()
    }
}

/// Evaluate a multi-input callback once, retaining its original error type.
/// Aliased inputs are distinct variables. Aliased outputs remain shared roots.
pub fn try_vjp_many<F, E>(
    f: F,
    inputs: &[Tensor],
) -> std::result::Result<(Vec<Tensor>, MultiPullback), TransformError<E>>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    if inputs.is_empty() {
        return Err(Error::InvalidArgument {
            op: "vjp",
            reason: "expected at least one input tensor",
        }
        .into());
    }
    try_vjp_leaves(f, inputs).and_then(|(out, pull)| {
        if out.is_empty() {
            return Err(Error::InvalidArgument {
                op: "vjp",
                reason: "expected at least one output tensor",
            }
            .into());
        }
        Ok((out, pull))
    })
}

/// Trace the dynamic leaves of a structured function. Empty products
/// have an empty list of slots and require no placeholder tensor.
pub fn try_vjp_leaves<F, E>(
    f: F,
    inputs: &[Tensor],
) -> std::result::Result<(Vec<Tensor>, MultiPullback), TransformError<E>>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    trace_many::<false, _, _>(f, inputs, true)
}

fn trace_many<const SYMBOLIC: bool, F, E>(
    f: F,
    inputs: &[Tensor],
    forward_mode: bool,
) -> std::result::Result<(Vec<Tensor>, MultiPullback), TransformError<E>>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    // A dtype is needed only to diagnose an invalid reentry.
    let layer = mode::next(inputs.first().map_or(DType::F32, Tensor::dtype))?;
    let layer = if forward_mode { layer.forward() } else { layer };
    let args = inputs
        .iter()
        .map(|x| {
            if SYMBOLIC && x.dtype().is_int() {
                Ok(x.clone())
            } else {
                temporary(x, &layer)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let _scope = mode::trace(&layer);
    let results = enable_grad(|| f(&args)).map_err(TransformError::Callback)?;
    let mut outputs = Vec::with_capacity(results.len());
    let values = results
        .into_iter()
        .map(|value| {
            if SYMBOLIC && value.dtype().is_int() {
                let mut output = Output::new(&value);
                output.parent = layer.parent;
                outputs.push(output);
                return Ok(value);
            }
            let (value, output) = project_output(value, &layer)?;
            outputs.push(output);
            Ok(value)
        })
        .collect::<Result<Vec<_>>>()?;
    let variables = args.iter().filter(|v| !SYMBOLIC || !v.dtype().is_int());
    let targets = variables.clone().map(Target::new).collect();
    let ids = variables.map(Tensor::id).collect();
    Ok((
        values,
        MultiPullback {
            parent: layer.parent,
            plan: Default::default(),
            outputs,
            targets,
            ids,
        },
    ))
}

/// Evaluate several tensor outputs and build a reusable pullback. Pass the
/// cotangents in the same order as the outputs. See [`vjp_structured`] for
/// nested cotangents.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::vjp_many};
/// let x = Tensor::full(2f64, (), &Device::Cpu)?;
/// let y = Tensor::full(3f64, (), &Device::Cpu)?;
/// let (_, pb) = vjp_many(|p| Ok(vec![p[0].mul(&p[1])?, p[0].add(&p[1])?]),
///                        &[x.clone(), y.clone()])?;
/// let grads = pb.apply(&[x, y])?;
/// assert_eq!(grads[0].to_scalar::<f64>()?, 9.);
/// assert_eq!(grads[1].to_scalar::<f64>()?, 7.);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn vjp_many<F>(f: F, inputs: &[Tensor]) -> Result<(Vec<Tensor>, MultiPullback)>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_vjp_many(f, inputs).map_err(core_error)
}

/// Evaluate f once and return its detached value and a reusable pullback.
pub fn vjp<F>(f: F, x: &Tensor) -> Result<(Tensor, Pullback)>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    try_vjp(f, x).map_err(core_error)
}

/// Transform a scalar-valued function into one returning the value and its
/// gradient. Each call performs a single forward evaluation.
pub fn value_and_grad<F>(f: F) -> impl Fn(&Tensor) -> Result<(Tensor, Tensor)>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    move |x| {
        let (value, pullback) = trace_single(&f, x, false).map_err(core_error)?;
        Ok((value, pullback.once()?))
    }
}

/// Return a reusable derivative of a scalar-valued function.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::grad};
/// let df = grad(|x| x.square()?.sum_all());
/// let x = Tensor::from_slice(&[2f64, -3.], 2, &Device::Cpu)?;
/// assert_eq!(df(&x)?.to_vec::<f64>()?, [4., -6.]);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn grad<F>(f: F) -> impl Fn(&Tensor) -> Result<Tensor>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    let both = value_and_grad(f);
    move |x| both(x).map(|(_, derivative)| derivative)
}

type ValueAndGradients = (Tensor, Vec<Tensor>);

/// Validated, ordered argument positions. Selected arguments acquire fresh
/// leaf identities even if they alias one another or already have history.
#[derive(Debug, Clone)]
pub struct Argnums(Box<[usize]>);

impl Argnums {
    pub fn new(positions: impl AsRef<[usize]>) -> Result<Self> {
        let positions = positions.as_ref();
        if positions.is_empty() {
            return Err(Error::InvalidArgument {
                op: "argnums",
                reason: "expected at least one argument position",
            });
        }
        let mut seen = HashSet::with_capacity(positions.len());
        if !positions.iter().all(|&i| seen.insert(i)) {
            return Err(Error::InvalidArgument {
                op: "argnums",
                reason: "duplicate argument position",
            });
        }
        Ok(Self(positions.into()))
    }

    /// Evaluate a callback with opaque, non-tensor arguments in the unselected
    /// positions. Bindings use None for such arguments and pass through their
    /// original objects. Callback failures keep their original type.
    pub fn try_value_and_grad<E>(
        &self,
        args: Vec<Option<Tensor>>,
        f: impl FnOnce(&[Option<Tensor>]) -> std::result::Result<Tensor, E>,
    ) -> std::result::Result<ValueAndGradients, TransformError<E>> {
        self.evaluate(args, Option::as_mut, f)
    }

    /// Binding adapter for auxiliary outputs. Only the scalar loss contributes
    /// a seed. The auxiliary result is detached before the reverse traversal.
    pub fn try_value_and_grad_with_aux<E, B: DetachAux>(
        &self,
        args: Vec<Option<Tensor>>,
        f: impl FnOnce(&[Option<Tensor>]) -> std::result::Result<(Tensor, B), E>,
    ) -> std::result::Result<WithAux<B, Vec<Tensor>>, TransformError<E>> {
        self.evaluate_aux(args, Option::as_mut, f)
    }

    fn evaluate<A, E>(
        &self,
        args: Vec<A>,
        tensor: impl Fn(&mut A) -> Option<&mut Tensor>,
        f: impl FnOnce(&[A]) -> std::result::Result<Tensor, E>,
    ) -> std::result::Result<ValueAndGradients, TransformError<E>> {
        self.evaluate_aux(args, tensor, |xs| f(xs).map(|t| (t, ())))
            .map(|((value, ()), gradients)| (value, gradients))
    }

    fn evaluate_aux<A, E, B: DetachAux>(
        &self,
        mut args: Vec<A>,
        tensor: impl Fn(&mut A) -> Option<&mut Tensor>,
        f: impl FnOnce(&[A]) -> std::result::Result<(Tensor, B), E>,
    ) -> std::result::Result<WithAux<B, Vec<Tensor>>, TransformError<E>> {
        let mut layer = None;
        let mut targets = Vec::with_capacity(self.0.len());
        let mut ids = Vec::with_capacity(self.0.len());
        for &index in &self.0 {
            let argument = args.get_mut(index).ok_or(Error::InvalidArgument {
                op: "argnums",
                reason: "argument position out of range",
            })?;
            let x = tensor(argument).ok_or(Error::InvalidArgument {
                op: "argnums",
                reason: "selected argument must be a Tensor",
            })?;
            let selected = match &layer {
                Some(l) => l,
                None => layer.insert(mode::next(x.dtype())?),
            };
            *x = temporary(x, selected)?;
            targets.push(Target::new(x));
            ids.push(x.id());
        }
        let layer = layer.expect("validated argument selection is nonempty");
        // Unselected positions are constants for this pass, but a partial
        // derivative may still depend on them in the enclosing transform.
        for arg in &mut args {
            if let Some(x) = tensor(arg)
                && x.requires_grad()
                && ids.binary_search(&x.id()).is_err()
            {
                check_input(x, &layer)?;
                if x.history().is_some_and(|n| n.layer.id.is_eager()) {
                    *x = x.detach();
                }
            }
        }
        let (value, output) = forward(|| f(&args), layer)?;
        drop(args);
        let mut table = output.reverse(None, Some(&ids))?;
        let gradients = targets
            .iter()
            .map(|target| target.gradient(table.remove(&target.id)))
            .collect::<Result<Vec<_>>>()?;
        Ok((value, gradients))
    }
}

/// Evaluate a scalar function once and return gradients in the requested
/// order. Empty and duplicate argument selections fail at construction, and
/// out-of-range positions fail before evaluating the function.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::value_and_grad_wrt};
/// let x = Tensor::full(3f64, (), &Device::Cpu)?;
/// let evaluate = value_and_grad_wrt(|xs| xs[0].mul(&xs[1]), [1, 0])?;
/// let (value, grads) = evaluate(&[x.clone(), x])?;
/// assert_eq!(value.to_scalar::<f64>()?, 9.);
/// assert_eq!(grads[0].to_scalar::<f64>()?, 3.);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn value_and_grad_wrt<F>(
    f: F,
    argnums: impl AsRef<[usize]>,
) -> Result<impl Fn(&[Tensor]) -> Result<ValueAndGradients>>
where
    F: Fn(&[Tensor]) -> Result<Tensor>,
{
    let selection = Argnums::new(argnums)?;
    Ok(move |xs: &[Tensor]| {
        selection
            .evaluate(xs.to_vec(), |x| Some(x), &f)
            .map_err(core_error)
    })
}

/// Return the partial derivatives of a scalar-valued function, ordered by
/// argument position as supplied to this transform.
pub fn grad_wrt<F>(
    f: F,
    argnums: impl AsRef<[usize]>,
) -> Result<impl Fn(&[Tensor]) -> Result<Vec<Tensor>>>
where
    F: Fn(&[Tensor]) -> Result<Tensor>,
{
    let both = value_and_grad_wrt(f, argnums)?;
    Ok(move |xs: &[Tensor]| both(xs).map(|(_, gradients)| gradients))
}

type WithAux<A, G> = ((Tensor, A), G);
type MultiValueWithAux<A> = WithAux<A, Vec<Tensor>>;
type MultiGradWithAux<A> = (Vec<Tensor>, A);

/// Return ((scalar value, detached auxiliary data), input gradient).
/// The callback runs once, including when auxiliary data contains tensors.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::value_and_grad_with_aux};
/// let evaluate = value_and_grad_with_aux(|x| Ok((x.square()?, x.mul_scalar(9f64)?)));
/// let ((loss, prediction), dx) = evaluate(&Tensor::full(2f64, (), &Device::Cpu)?)?;
/// assert_eq!(prediction.to_scalar::<f64>()?, 18.);
/// assert_eq!(dx.to_scalar::<f64>()?, 4.);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn value_and_grad_with_aux<F, A: DetachAux>(
    f: F,
) -> impl Fn(&Tensor) -> Result<WithAux<A, Tensor>>
where
    F: Fn(&Tensor) -> Result<(Tensor, A)>,
{
    move |x| {
        let layer = mode::next(x.dtype())?;
        let input = temporary(x, &layer)?;
        let (value, output) = forward(|| f(&input), layer).map_err(core_error)?;
        let pullback = Pullback {
            plan: Default::default(),
            output,
            target: Target::new(&input),
        };
        Ok((value, pullback.once()?))
    }
}

/// Return the input gradient and detached auxiliary data.
pub fn grad_with_aux<F, A: DetachAux>(f: F) -> impl Fn(&Tensor) -> Result<(Tensor, A)>
where
    F: Fn(&Tensor) -> Result<(Tensor, A)>,
{
    let both = value_and_grad_with_aux(f);
    move |x| both(x).map(|((_, aux), grad)| (grad, aux))
}

/// Return a scalar, auxiliary data and partial derivatives in requested order.
pub fn value_and_grad_wrt_with_aux<F, A: DetachAux>(
    f: F,
    argnums: impl AsRef<[usize]>,
) -> Result<impl Fn(&[Tensor]) -> Result<MultiValueWithAux<A>>>
where
    F: Fn(&[Tensor]) -> Result<(Tensor, A)>,
{
    let selection = Argnums::new(argnums)?;
    Ok(move |xs: &[Tensor]| {
        selection
            .evaluate_aux(xs.to_vec(), |x| Some(x), &f)
            .map_err(core_error)
    })
}

/// Return the selected gradients and detached auxiliary data.
pub fn grad_wrt_with_aux<F, A: DetachAux>(
    f: F,
    argnums: impl AsRef<[usize]>,
) -> Result<impl Fn(&[Tensor]) -> Result<MultiGradWithAux<A>>>
where
    F: Fn(&[Tensor]) -> Result<(Tensor, A)>,
{
    let both = value_and_grad_wrt_with_aux(f, argnums)?;
    Ok(move |xs: &[Tensor]| both(xs).map(|((_, aux), grads)| (grads, aux)))
}

fn core_error(err: TransformError<Error>) -> Error {
    match err {
        TransformError::Core(e) | TransformError::Callback(e) => e,
    }
}

impl Target {
    fn spec(&self) -> super::TensorSpec {
        super::TensorSpec {
            shape: self.shape.clone(),
            dtype: self.dtype,
            device: self.device.clone(),
        }
    }
}

impl Output {
    fn spec(&self) -> super::TensorSpec {
        super::TensorSpec {
            shape: self.shape.clone(),
            dtype: self.dtype,
            device: self.device.clone(),
        }
    }
}
