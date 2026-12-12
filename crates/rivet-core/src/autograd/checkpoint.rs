//! Rematerialization for unary, replayable functions. The retained node
//! owns the input value and a replay recipe, never the interior activation graph.
pub(crate) mod streams;

use super::{
    AutogradError, AutogradErrorKind, VjpRule,
    graph::{Node, SavedTensor},
    is_grad_enabled, mode, no_grad, rules, vjp,
};
use crate::{DType, Error, Result, Tensor};
use std::{cell::Cell, fmt, mem::DropGuard, sync::Arc};

type Function = dyn Fn(&Tensor) -> Result<Tensor> + Send + Sync;

thread_local! {
    // Some(EAGER) is the detached forward. During replay only the local
    // function's temporary graph can contribute differentiable operands.
    static ALLOWED: Cell<Option<mode::TraceId>> = const { Cell::new(None) };
}

fn unsupported(x: &Tensor, reason: &str) -> Error {
    Error::Autograd(AutogradError {
        kind: AutogradErrorKind::BackwardUnsupported,
        op: "checkpoint",
        dtype: x.dtype(),
        reason: format!("shape {:?}: {reason}", x.dims()).into(),
    })
}

#[inline]
pub(crate) fn check_capture<'a>(inputs: impl Iterator<Item = &'a Tensor>) -> Result<()> {
    if let Some(expected) = ALLOWED.get() {
        for x in inputs {
            if x.history()
                .is_some_and(|n| expected.is_eager() || n.layer.id != expected)
            {
                return Err(unsupported(
                    x,
                    "captured tracked tensors must be explicit inputs or detached constants",
                ));
            }
        }
    }
    Ok(())
}

fn invoke(f: &Function, x: &Tensor, layer: mode::TraceId) -> Result<Tensor> {
    let _restore = DropGuard::new(ALLOWED.replace(Some(layer)), |old| ALLOWED.set(old));
    let result = f(x)?;
    // A closure can return a captured tensor without running an operation.
    check_capture(std::iter::once(&result))?;
    if !matches!(result.dtype(), DType::F32 | DType::F64) {
        return Err(unsupported(
            &result,
            "checkpoint output must be float32 or float64",
        ));
    }
    Ok(result)
}

struct Plan {
    input: Arc<SavedTensor>,
    function: Arc<Function>,
    draws: streams::Trace,
    precision: Option<super::MixedPrecision>,
}

#[derive(Clone)]
pub(crate) struct CheckpointRule(Arc<Plan>);

impl fmt::Debug for CheckpointRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Checkpoint")
            .field("input", &self.0.input)
            .field("random_sites", &self.0.draws.len())
            .finish()
    }
}

impl CheckpointRule {
    pub(super) fn push(&self, node: &Node, direction: &Tensor) -> Result<Tensor> {
        let x = rules::project_input(node, &self.0.input, 0)?;
        let (_, tangent) = super::jvp(|t| self.replay(t), &x, direction)?;
        Ok(tangent)
    }

    fn replay(&self, t: &Tensor) -> Result<Tensor> {
        let _precision = super::AutocastGuard::new(self.0.precision);
        streams::replay(&self.0.draws, || {
            invoke(&*self.0.function, t, mode::active().id)
        })
    }

    pub(super) fn apply(&self, node: &Node, grad: &Tensor) -> Result<Tensor> {
        let x = rules::project_input(node, &self.0.input, 0)?;
        let _scope = mode::local_reverse();
        let (y, pull) = vjp(|t| self.replay(t), &x)?;
        if grad.shape() != y.shape()
            || grad.dtype() != y.dtype()
            || !grad.device().same_device(y.device())
        {
            return Err(unsupported(
                &y,
                "recomputed output changed shape, dtype or device",
            ));
        }
        pull.apply(grad)
    }

    pub(super) fn snapshot_bytes(&self) -> usize {
        super::inspection::saved_bytes([Some(&self.0.input)])
    }
}

/// Run a unary function without retaining its intermediate activations.
/// Its reverse pass recomputes the function once per traversal. The callback
/// must be replayable, including on a different thread. Pass dependencies
/// through the explicit input and capture only untracked constants.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::checkpoint};
/// let x = Tensor::full(3f64, (), &Device::Cpu)?.require_grad()?;
/// checkpoint(|t| t.square()?.square(), &x)?.backward()?;
/// assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?,108.);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn checkpoint<F>(f: F, x: &Tensor) -> Result<Tensor>
where
    F: Fn(&Tensor) -> Result<Tensor> + Send + Sync + 'static,
{
    if !is_grad_enabled() {
        let y = f(x)?;
        return Ok(if y.requires_grad() { y.detach() } else { y });
    }
    if !x.requires_grad() {
        return f(x);
    }
    let (y, draws) = streams::record(|| no_grad(|| invoke(&f, &x.detach(), mode::TraceId::EAGER)))?;
    y.record([x], || {
        Ok(VjpRule::Checkpoint(CheckpointRule(Arc::new(Plan {
            input: x.save_value("checkpoint")?,
            function: Arc::new(f),
            draws,
            precision: super::current_autocast(),
        }))))
    })
}

/// A replayable stage with an estimated nonnegative cost in caller units.
#[derive(Clone)]
pub struct CheckpointStage {
    function: Arc<Function>,
    pub cost: usize,
}

impl CheckpointStage {
    pub fn new<F>(function: F, cost: usize) -> Self
    where
        F: Fn(&Tensor) -> Result<Tensor> + Send + Sync + 'static,
    {
        Self {
            function: Arc::new(function),
            cost,
        }
    }
}

/// Select which groups of a sequential model to recompute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointPolicy {
    /// Retain the normal graph for every stage.
    Save,
    /// Checkpoint groups of at most this positive number of stages.
    Fixed(usize),
    /// Limit each group's recomputation cost. A stage more expensive
    /// than this budget keeps its ordinary activation graph.
    Cost(usize),
}

/// Evaluate a chain of unary functions with fixed-size or cost-limited
/// segments. A zero cost budget saves every positive-cost stage.
pub fn checkpoint_sequential(
    stages: &[CheckpointStage],
    input: &Tensor,
    policy: CheckpointPolicy,
) -> Result<Tensor> {
    if policy == CheckpointPolicy::Fixed(0) {
        return Err(Error::InvalidArgument {
            op: "checkpoint_sequential",
            reason: "segment_size must be positive",
        });
    }
    let mut value = input.clone();
    let mut i = 0;
    while i < stages.len() {
        let count = match policy {
            _ if !value.requires_grad() || !is_grad_enabled() => 0,
            CheckpointPolicy::Save => 0,
            CheckpointPolicy::Fixed(size) => size.min(stages.len() - i),
            CheckpointPolicy::Cost(mut remaining) => {
                let mut n = 0;
                for stage in &stages[i..] {
                    if stage.cost > remaining {
                        break;
                    }
                    remaining -= stage.cost;
                    n += 1;
                }
                n
            }
        };
        if count == 0 {
            value = (stages[i].function)(&value)?;
            i += 1;
        } else {
            let segment = stages[i..i + count].to_vec();
            value = checkpoint(
                move |x| {
                    segment
                        .iter()
                        .try_fold(x.clone(), |v, stage| (stage.function)(&v))
                },
                &value,
            )?;
            i += count;
        }
    }
    if !is_grad_enabled() && value.requires_grad() {
        Ok(value.detach())
    } else {
        Ok(value)
    }
}
