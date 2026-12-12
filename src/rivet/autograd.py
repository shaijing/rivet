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
    ComplexLinearization,
    ComplexPullback,
    CudaDonationBuffer,
    CudaLinearizedProgram,
    CudaLinearMap,
    CudaMesh,
    CudaMeshProgram,
    CudaProgram,
    DonationBuffer,
    Expr,
    Gradients,
    Graph,
    GraphNode,
    HookHandle,
    ImplicitOperator,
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
    ProgramEffect,
    Pullback,
    Tensor,
    TensorSpec,
    _complex_value_and_grad,
    _holomorphic_grad,
    _static_fori_loop,
    autocast,
    backward_many,
    checkpoint,
    checkpoint_sequential,
    complex_jvp,
    complex_linearize,
    complex_vjp,
    cond,
    current_autocast,
    custom_linear_solve,
    custom_root,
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
    scan,
    sgd_step,
    switch,
    unregister_pytree_node,
)
from ._rivet import (
    while_loop as _eager_while_loop,
)
from ._vmap import custom_vmap, vmap

jacobian = jacrev

__all__ = [
    "AutogradError",
    "CompiledProgram",
    "ComplexLinearization",
    "ComplexPullback",
    "CudaDonationBuffer",
    "CudaLinearMap",
    "CudaLinearizedProgram",
    "CudaMesh",
    "CudaMeshProgram",
    "CudaProgram",
    "DonationBuffer",
    "Expr",
    "Gradients",
    "Graph",
    "GraphNode",
    "HookHandle",
    "ImplicitOperator",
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
    "ProgramEffect",
    "Pullback",
    "SymbolicLinearization",
    "Tangent",
    "TensorSpec",
    "TreeSpec",
    "autocast",
    "backward_many",
    "checkpoint",
    "checkpoint_sequential",
    "complex_grad",
    "complex_jvp",
    "complex_linearize",
    "complex_value_and_grad",
    "complex_vjp",
    "cond",
    "current_autocast",
    "custom_jvp",
    "custom_linear_solve",
    "custom_root",
    "custom_vjp",
    "custom_vmap",
    "detect_anomaly",
    "directional_derivative",
    "enable_grad",
    "eval_shape",
    "fori_loop",
    "grad",
    "gradcheck",
    "gradgradcheck",
    "gradients",
    "graph",
    "hessian",
    "hessian_operator",
    "holomorphic_grad",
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
    "scan",
    "sgd_step",
    "switch",
    "tree_flatten",
    "unregister_pytree_node",
    "value_and_grad",
    "vjp",
    "vmap",
    "while_loop",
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


def fori_loop(lower, upper, body_fun, init_val, *, max_steps=None):
    """Use static unfolding for integer bounds and bounded replay for tensor bounds."""
    if type(lower) is int and type(upper) is int and max_steps is None:
        return _static_fori_loop(lower, upper, body_fun, init_val)
    if max_steps is None:
        raise TypeError("tensor loop bounds require max_steps")
    if isinstance(init_val, Expr):
        return init_val._fori_loop(lower, upper, body_fun, max_steps)
    from ._rivet import _dynamic_fori_loop

    return _dynamic_fori_loop(lower, upper, body_fun, init_val, max_steps=max_steps)


def while_loop(cond_fun, body_fun, init_val, *, max_steps):
    """Evaluate at most max_steps updates, preserving the carry signature."""
    if isinstance(init_val, Expr):
        return init_val._while_loop(cond_fun, body_fun, max_steps)
    return _eager_while_loop(cond_fun, body_fun, init_val, max_steps=max_steps)


def complex_value_and_grad(f):
    """Differentiate a real scalar objective in interleaved complex coordinates."""
    return lambda x: _complex_value_and_grad(f, x)


def complex_grad(f):
    """Return the real-inner-product gradient, dx + i dy."""
    return lambda x: _complex_value_and_grad(f, x)[1]


def holomorphic_grad(f):
    """Differentiate a complex scalar output after checking local complex linearity."""
    return lambda x: _holomorphic_grad(f, x)
