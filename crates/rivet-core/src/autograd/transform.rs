//! Single-input transforms. Temporary leaf identity isolates each invocation
//! from the caller's gradient slots and any other tensors captured by f.
use super::{AutogradError, AutogradErrorKind, Output, enable_grad, mode, reject_temporary};
use crate::{DType, Device, Error, Result, Shape, Tensor, TensorId};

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
    target: TensorId,
    shape: Shape,
    dtype: DType,
    device: Device,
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
        match self.output.reverse(seed, Some(self.target))? {
            Some(grad) => Ok(grad),
            None => Tensor::zeros(&self.shape, self.dtype, &self.device),
        }
    }
}

/// Run the forward pass with a fallible callback and preserve its error type.
/// Use [`vjp`] for ordinary Rust functions returning [`crate::Result`].
pub fn try_vjp<F, E>(f: F, x: &Tensor) -> std::result::Result<(Tensor, Pullback), TransformError<E>>
where
    F: FnOnce(&Tensor) -> std::result::Result<Tensor, E>,
{
    let _scope = mode::enter_derivative("vjp", x.dtype())?;
    reject_temporary(x, "vjp")?;
    let input = x.temporary_leaf("vjp")?;
    let y = enable_grad(|| f(&input)).map_err(TransformError::Callback)?;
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
    let pullback = Pullback {
        output,
        target: input.id(),
        shape: x.shape().clone(),
        dtype: x.dtype(),
        device: x.device().clone(),
    };
    let value = if y.requires_grad() { y.detach() } else { y };
    Ok((value, pullback))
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
