//! Positional transforms. Temporary leaf identity isolates each invocation
//! from the caller's gradient slots and any other tensors captured by f.
use super::{AutogradError, AutogradErrorKind, Output, enable_grad, mode, reject_temporary};
use crate::{DType, Device, Error, Result, Shape, Tensor, TensorId};
use std::collections::HashSet;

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
    /// Compute Jᵀ times the supplied cotangent, without accumulating into leaves.
    pub fn apply(&self, seed: &Tensor) -> Result<Tensor> {
        self.run(Some(seed))
    }

    /// Use scalar one as the seed. Only valid for rank-zero outputs.
    pub fn apply_scalar(&self) -> Result<Tensor> {
        self.run(None)
    }

    fn run(&self, seed: Option<&Tensor>) -> Result<Tensor> {
        let mut gradients = self.output.reverse(seed, Some(&[self.target.id]))?;
        self.target.gradient(gradients.remove(&self.target.id))
    }
}

/// Run the forward pass with a fallible callback and preserve its error type.
/// Use [`vjp`] for ordinary Rust functions returning [`crate::Result`].
pub fn try_vjp<F, E>(f: F, x: &Tensor) -> std::result::Result<(Tensor, Pullback), TransformError<E>>
where
    F: FnOnce(&Tensor) -> std::result::Result<Tensor, E>,
{
    let input = temporary(x)?;
    let (value, output) = forward(|| f(&input), input.dtype())?;
    Ok((
        value,
        Pullback {
            output,
            target: Target::new(&input),
        },
    ))
}

fn temporary(x: &Tensor) -> Result<Tensor> {
    reject_temporary(x, "vjp")?;
    x.temporary_leaf("vjp")
}

fn forward<E>(
    f: impl FnOnce() -> std::result::Result<Tensor, E>,
    dtype: DType,
) -> std::result::Result<(Tensor, Output), TransformError<E>> {
    let _scope = mode::enter_derivative("vjp", dtype)?;
    let y = enable_grad(f).map_err(TransformError::Callback)?;
    if !matches!(y.dtype(), DType::F32 | DType::F64) {
        return Err(Error::Autograd(AutogradError {
            kind: AutogradErrorKind::BackwardUnsupported,
            op: "vjp",
            dtype: y.dtype(),
            reason: "function output must be float32 or float64".into(),
        })
        .into());
    }
    let mut output = Output::new(&y);
    // A function returning only a captured value has a zero derivative.
    // Avoid retaining its unrelated graph for the pullback's lifetime.
    output.root = output.root.filter(|root| root.has_temporary);
    let value = if y.requires_grad() { y.detach() } else { y };
    Ok((value, output))
}

/// Evaluate f once and return its detached value and a reusable pullback.
pub fn vjp<F>(f: F, x: &Tensor) -> Result<(Tensor, Pullback)>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    try_vjp(f, x).map_err(|error| match error {
        TransformError::Core(e) | TransformError::Callback(e) => e,
    })
}

/// Transform a scalar-valued function into one returning the value and its
/// gradient. Each call performs a single forward evaluation.
pub fn value_and_grad<F>(f: F) -> impl Fn(&Tensor) -> Result<(Tensor, Tensor)>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    move |x| {
        let (value, pullback) = vjp(&f, x)?;
        Ok((value, pullback.apply_scalar()?))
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

    fn evaluate<A, E>(
        &self,
        mut args: Vec<A>,
        tensor: impl Fn(&mut A) -> Option<&mut Tensor>,
        f: impl FnOnce(&[A]) -> std::result::Result<Tensor, E>,
    ) -> std::result::Result<ValueAndGradients, TransformError<E>> {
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
            *x = temporary(x)?;
            targets.push(Target::new(x));
            ids.push(x.id());
        }
        // Unselected positions are constants. Remove existing histories so
        // they neither build unnecessary branches nor receive any gradients.
        for arg in &mut args {
            if let Some(x) = tensor(arg)
                && x.requires_grad()
                && ids.binary_search(&x.id()).is_err()
            {
                reject_temporary(x, "vjp")?;
                *x = x.detach();
            }
        }
        let (value, output) = forward(|| f(&args), targets[0].dtype)?;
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
            .map_err(|error| match error {
                TransformError::Core(e) | TransformError::Callback(e) => e,
            })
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
