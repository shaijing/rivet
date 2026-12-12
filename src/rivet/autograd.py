"""Function transforms, differentiation and thread-local recording controls."""

from ._autograd_transforms import (
    Linearization,
    SymbolicLinearization,
    Tangent,
    TreeSpec,
    directional_derivative,
    grad,
    hessian,
    hessian_operator,
    hvp,
    jacfwd,
    jacobian_operator,
    jacrev,
    jvp,
    jvp_symbolic,
    linear_transpose,
    linearize,
    linearize_symbolic,
    tree_flatten,
    value_and_grad,
    vjp,
)
from ._custom_autograd import custom_jvp, custom_vjp
from ._rivet import (
    AutogradError,
    CompiledProgram,
    Expr,
    Gradients,
    Graph,
    GraphNode,
    HookHandle,
    Jit,
    JvpStats,
    LinearBatchStats,
    LinearizedProgram,
    LinearMap,
    LossScaler,
    MixedPrecision,
    Primitive,
    PrimitiveCapability,
    PrimitiveId,
    PrimitiveRegistry,
    Program,
    Pullback,
    Tensor,
    TensorSpec,
    autocast,
    backward_many,
    checkpoint,
    checkpoint_sequential,
    current_autocast,
    detect_anomaly,
    enable_grad,
    eval_shape,
    gradcheck,
    gradgradcheck,
    gradients,
    graph,
    is_grad_enabled,
    make_ir,
    no_grad,
    parallel_backward,
    register_pytree_node,
    sgd_step,
    unregister_pytree_node,
)
from ._vmap import custom_vmap, vmap

jacobian = jacrev

__all__ = [
    "AutogradError",
    "CompiledProgram",
    "Expr",
    "Gradients",
    "Graph",
    "GraphNode",
    "HookHandle",
    "Jit",
    "JvpStats",
    "LinearBatchStats",
    "LinearMap",
    "Linearization",
    "LinearizedProgram",
    "LossScaler",
    "MixedPrecision",
    "Primitive",
    "PrimitiveCapability",
    "PrimitiveId",
    "PrimitiveRegistry",
    "Program",
    "Pullback",
    "SymbolicLinearization",
    "Tangent",
    "TensorSpec",
    "TreeSpec",
    "autocast",
    "backward_many",
    "checkpoint",
    "checkpoint_sequential",
    "current_autocast",
    "custom_jvp",
    "custom_vjp",
    "custom_vmap",
    "detect_anomaly",
    "directional_derivative",
    "enable_grad",
    "eval_shape",
    "grad",
    "gradcheck",
    "gradgradcheck",
    "gradients",
    "graph",
    "hessian",
    "hessian_operator",
    "hvp",
    "is_grad_enabled",
    "jacfwd",
    "jacobian",
    "jacobian_operator",
    "jacrev",
    "jit",
    "jvp",
    "jvp_symbolic",
    "linear_transpose",
    "linearize",
    "linearize_symbolic",
    "make_ir",
    "no_grad",
    "parallel_backward",
    "register_pytree_node",
    "sgd_step",
    "tree_flatten",
    "unregister_pytree_node",
    "value_and_grad",
    "vjp",
    "vmap",
]


def jit(f=None, *, static_argnums=()):
    """Compile pure array programs for the host CPU using clang.

    Calls with the same input shapes, dtypes, devices and static configuration
    reuse the same code. Tensor values are dynamic. Immutable scalar parameters
    are specialized by value. Use lower(*specs) to compile before execution.
    """
    if type(static_argnums) is int:
        static_argnums = (static_argnums,)
    if not isinstance(static_argnums, tuple) or any(
        type(i) is not int for i in static_argnums
    ):
        raise TypeError("static_argnums must be an integer or tuple of integers")
    if f is None:
        return lambda fn: jit(fn, static_argnums=static_argnums)
    if getattr(f, "__objclass__", None) is Tensor:
        f = getattr(Expr, f.__name__, f)
    return Jit(f, static_argnums)
