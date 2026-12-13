//! Gradient recording, leaf state and diagnostics for reverse-mode differentiation.
//! Explicit backward accumulates into leaves. Function transforms return gradients directly.

mod accumulation;
mod scientific;
pub use scientific::{OdeOptions, OdeSolution, OdeStrategy, implicit_ridge, ode_solve};
mod curvature;
pub use curvature::{
    CurvatureOperator, FisherMetric, SparseDerivative, SparsityPattern, fisher_operator,
    fisher_vector_product, gauss_newton_operator, gauss_newton_product, sparse_hessian,
    sparse_jacobian,
};
mod complex;
pub use complex::{
    ComplexLinearization, ComplexPullback, complex_grad, complex_jvp, complex_linearize,
    complex_value_and_grad, complex_vjp, holomorphic_grad,
};
mod implicit;
pub use implicit::{ImplicitOperator, SolveOptions, custom_linear_solve, custom_root};
mod loops;
mod scan;
pub use loops::{LoopBound, dynamic_fori_loop, while_loop};
pub use scan::{ScanOptions, ScanValue, fori_loop, scan, scan_with};
mod auxiliary;
mod with_aux;
pub use with_aux::*;
pub(crate) mod checkpoint;
mod consume;
mod custom;
pub(crate) mod debug;
pub use checkpoint::{CheckpointPolicy, CheckpointStage, checkpoint, checkpoint_sequential};
pub use custom::{CustomJvp, CustomVjp, custom_jvp, custom_vjp};
pub use debug::{AnomalyGuard, AnomalyOptions, HookHandle, detect_anomaly};
mod check;
mod engine;
pub use check::{
    GradCheckOptions, NonSmooth, gradcheck, gradgradcheck, try_gradcheck, try_gradgradcheck,
};
mod inspection;
mod ir;
pub use inspection::{Graph, GraphNode, graph};
pub use ir::ProgramEffect;
pub use ir::linear::CustomDerivative;
pub(crate) use ir::linear::TapeFragment;
pub use ir::linear::{
    ExprLinearMap, hessian_expr, hvp_expr, linear_transpose_expr, linearize_expr,
};
pub use ir::linear::{
    LinearBatchStats, LinearMap, LinearizedProgram, VerifiedLinearProgram, transpose,
};
pub use ir::{
    Branch, CompiledProgram, Expr, FrozenProgram, IndexAction, Instruction, Jit, Primitive,
    PrimitiveCapability, PrimitiveId, PrimitiveRef, PrimitiveRegistry, PrimitiveTangent,
    PrimitiveTransform, Program, RandomDraw, StaticJit, TensorSpec, branch_index, cond, eval_shape,
    jit, jit_with_static, make_ir, switch, tracing_ir, try_make_ir,
};
#[cfg(feature = "nvidia-cuda")]
pub use ir::{CudaLinearMap, CudaLinearizedProgram, CudaMesh, CudaMeshProgram, CudaProgram};
pub use ir::{jet, jet2};
mod jacobian;
pub(crate) mod vmap;
pub use jacobian::jacrev as jacobian;
pub use jacobian::{
    directional_derivative, directional_many, hessian, hessian_many, hessian_operator,
    hessian_operator_many, hessian_outputs, hvp, hvp_many, jacfwd, jacfwd_many, jacobian_operator,
    jacobian_operator_many, jacrev, jacrev_many, try_directional_many, try_hessian_many,
    try_hessian_operator_many, try_hessian_outputs, try_hvp_many, try_jacfwd_many,
    try_jacobian_operator_many, try_jacrev_many,
};
pub use vmap::{
    VmapOptions, VmapRandomness, custom_vmap, try_custom_vmap, try_vmap, vmap, vmap_with,
};
mod gradients;
mod parameters;
pub(crate) mod precision;
mod query;
mod registry;
pub use registry::{PyTreeKey, PyTreeNode, register_pytree_node, unregister_pytree_node};
mod scaler;
mod update;
use engine::Destination;
pub use engine::parallel::{ParallelGuard, ParallelOptions, parallel_backward};
pub use gradients::Gradients;
pub use parameters::{
    Config, Tree, TreeLinearization, TreePullback, TreeSpec, TreeSymbolicLinearization,
    directional_tree, grad_tree, hessian_operator_tree, hessian_tree, hvp_tree, jacfwd_tree,
    jacobian_operator_tree, jacrev_tree, jvp_symbolic_tree, jvp_tree, linear_transpose_tree,
    linearize_symbolic_tree, linearize_tree, sgd_step_tree, tree_flatten, value_and_grad_tree,
    vjp_tree,
};
pub use precision::{AutocastGuard, MixedPrecision, autocast, current_autocast};
pub use query::{
    GradOptions, UnusedGrad, backward_many, backward_many_retain, gradients, gradients_with_graph,
};
pub use scaler::{LossScaleState, LossScaler};
pub use update::{sgd_step, sgd_step_many};
pub(crate) mod graph;
pub(crate) mod mode;
mod rules;
mod transform;
pub use auxiliary::DetachAux;
pub(crate) use graph::VjpRule;
pub use mode::{GradModeGuard, enable_grad, is_grad_enabled, no_grad};
pub(crate) use rules::{
    ActivationRule, AdvancedRule, AffineRule, ArithmeticRule, ExtremeRule, GridRule, IndexRule,
    InterpolationRule, LocalOp, MaskRule, NormRule, OrderingRule, PaddingRule, ShapeRule,
    SpatialRule, SpectralRule, StatisticsRule, StructuredRule, UnaryRule, VectorRule, sum_to_shape,
};
pub use transform::{
    Argnums, JvpStats, Linearization, MultiPullback, Pullback, StructuredPullback,
    SymbolicLinearization, Tangent, TensorTree, TransformError, grad, grad_with_aux, grad_wrt,
    grad_wrt_with_aux, jvp, jvp_many, jvp_symbolic_many, linear_transpose, linear_transpose_many,
    linearize, linearize_many, linearize_symbolic_many, try_jvp_many, try_linearize_many,
    try_linearize_symbolic_many, try_vjp, try_vjp_leaves, try_vjp_many, try_vjp_structured,
    value_and_grad, value_and_grad_with_aux, value_and_grad_wrt, value_and_grad_wrt_with_aux, vjp,
    vjp_many, vjp_structured,
};

use crate::{DType, Device, Error, Result, Shape, Tensor, TensorId};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

/// Machine-readable category shared with the Python bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AutogradErrorKind {
    /// Explicit backward was called on a value without a graph.
    NoGraph,
    /// The value cannot become a differentiable leaf.
    InvalidLeaf,
    /// The seed is missing or has an incompatible shape, dtype or device.
    SeedMismatch,
    /// An operation has no backward rule for these inputs.
    BackwardUnsupported,
    /// The requested transform would differentiate a gradient.
    HigherOrderUnsupported,
    /// A previous panic poisoned a leaf's gradient lock.
    LockPoisoned,
    Anomaly,
    InvalidProgram,
    ResidualMismatch,
    Consumed,
    BackwardInProgress,
}

impl AutogradErrorKind {
    /// Stable spelling for diagnostics and Python's `AutogradError.kind`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::NoGraph => "NoGraph",
            Self::InvalidLeaf => "InvalidLeaf",
            Self::SeedMismatch => "SeedMismatch",
            Self::BackwardUnsupported => "BackwardUnsupported",
            Self::HigherOrderUnsupported => "HigherOrderUnsupported",
            Self::LockPoisoned => "LockPoisoned",
            Self::Anomaly => "Anomaly",
            Self::InvalidProgram => "InvalidProgram",
            Self::ResidualMismatch => "ResidualMismatch",
            Self::Consumed => "Consumed",
            Self::BackwardInProgress => "BackwardInProgress",
        }
    }
}

/// A differentiation failure, exposed through [`crate::Error::Autograd`].
/// Callers should branch on `kind` instead of parsing the diagnostic.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{} in {op} ({}): {reason}", .kind.name(), .dtype.name())]
pub struct AutogradError {
    pub kind: AutogradErrorKind,
    /// Operation or API entry point reporting the failure.
    pub op: &'static str,
    /// Dtype of the affected value, or of the output for seed errors.
    pub dtype: DType,
    /// Context such as the expected and actual seed shapes.
    pub reason: Cow<'static, str>,
}

/// A pullback needs the root and output metadata for seed validation, but
/// does not need to keep the output allocation alive.
struct Output {
    root: Option<Arc<graph::Node>>,
    parent: mode::TraceId,
    shape: Shape,
    dtype: DType,
    device: Device,
}

impl Output {
    fn new(value: &Tensor) -> Self {
        Self {
            root: value.history().cloned(),
            parent: mode::TraceId::EAGER,
            shape: value.shape().clone(),
            dtype: value.dtype(),
            device: value.device().clone(),
        }
    }

    fn reverse(
        &self,
        seed: Option<&Tensor>,
        targets: Option<&[TensorId]>,
    ) -> Result<HashMap<TensorId, Tensor>> {
        let op = if targets.is_none() {
            "backward"
        } else if seed.is_some() {
            "vjp"
        } else {
            "grad"
        };
        match targets {
            Some(ids) => reverse_many(std::slice::from_ref(self), &[seed], ids, op),
            None => execute(
                std::slice::from_ref(self),
                &[seed],
                Destination::Slots { retain: false },
                op,
            ),
        }
    }
}

fn reject_temporary(value: &Tensor, op: &'static str) -> Result<()> {
    if value
        .history()
        .is_some_and(|node| !node.layer.id.is_eager())
    {
        return Err(higher_order(op, value.dtype()));
    }
    Ok(())
}

pub(crate) fn higher_order(op: &'static str, dtype: DType) -> Error {
    Error::Autograd(AutogradError {
        kind: AutogradErrorKind::HigherOrderUnsupported,
        op,
        dtype,
        reason: "unrelated or escaped transform, or reentrant reverse pass".into(),
    })
}

pub(crate) fn backward(value: &Tensor, seed: Option<&Tensor>) -> Result<()> {
    reject_temporary(value, "backward")?;
    Output::new(value).reverse(seed, None)?;
    Ok(())
}

/// Accumulate gradients without consuming the root's backward record.
/// This never makes the published leaf gradients differentiable.
pub fn backward_retain(value: &Tensor, seed: Option<&Tensor>) -> Result<()> {
    reject_temporary(value, "backward")?;
    execute(
        &[Output::new(value)],
        &[seed],
        Destination::Slots { retain: true },
        "backward",
    )?;
    Ok(())
}

fn reverse_many(
    outputs: &[Output],
    seeds: &[Option<&Tensor>],
    targets: &[TensorId],
    op: &'static str,
) -> Result<HashMap<TensorId, Tensor>> {
    execute(outputs, seeds, Destination::Transform(targets), op)
}

fn execute(
    outputs: &[Output],
    seeds: &[Option<&Tensor>],
    destination: Destination<'_>,
    op: &'static str,
) -> Result<HashMap<TensorId, Tensor>> {
    execute_with_plan(outputs, seeds, destination, op, None)
}

fn execute_with_plan(
    outputs: &[Output],
    seeds: &[Option<&Tensor>],
    destination: Destination<'_>,
    op: &'static str,
    cache: Option<&engine::PlanCache>,
) -> Result<HashMap<TensorId, Tensor>> {
    let first = outputs.first().ok_or(Error::InvalidArgument {
        op,
        reason: "expected at least one output",
    })?;
    if outputs.iter().any(|o| o.parent != first.parent) {
        return Err(higher_order(op, first.dtype));
    }
    let _precision = AutocastGuard::new(None);
    let recording = matches!(destination, Destination::Recorded(_));
    let parent = if recording {
        mode::active().id
    } else if matches!(destination, Destination::Transform(_)) {
        pullback_scope(first.parent, seeds.iter().filter_map(|s| *s))
    } else {
        first.parent
    };
    let _scope = mode::reverse(op, first.dtype, parent)?;
    let _recording = GradModeGuard::new(recording || !parent.is_eager());
    if let Destination::Slots { retain } = destination {
        consume::transaction(outputs, op, retain, || {
            engine::run(outputs, seeds, destination, op, cache)
        })
    } else {
        engine::run(outputs, seeds, destination, op, cache)
    }
}

// A cached pullback is a linear function of its explicit cotangents.
// Permit a new transform over these slots only while its original
// context is reachable. The reverse guard still rejects engine reentry.
fn pullback_scope<'a>(
    parent: mode::TraceId,
    mut seeds: impl Iterator<Item = &'a Tensor>,
) -> mode::TraceId {
    let active = mode::active();
    if active.id != parent
        && active.contains_id(parent)
        && seeds.any(|s| {
            s.history()
                .is_some_and(|n| !n.layer.id.is_eager() && active.contains(&n.layer))
        })
    {
        return active.id;
    }
    parent
}
