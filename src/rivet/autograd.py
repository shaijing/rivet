"""Function transforms, differentiation and thread-local recording controls."""

from . import _rivet as _native
from ._autograd.custom import custom_jvp, custom_vjp
from ._autograd.transforms import (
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
from ._autograd.vmap import custom_vmap, vmap
from ._rivet import (
    AbstractEvaluation,
    AttrSchema,
    AutogradError,
    BackendRegistry,
    CompiledProgram,
    ComplexLinearization,
    ComplexPullback,
    CurvatureOperator,
    DimExpr,
    DonationBuffer,
    ElementType,
    Expr,
    ExprLinearMap,
    FrozenBuilder,
    FrozenProgram,
    Gradients,
    Graph,
    GraphNode,
    HookHandle,
    ImplicitOperator,
    IrLinearization,
    Jit,
    JvpStats,
    LinearBatchStats,
    LinearizedProgram,
    LinearMap,
    LossScaler,
    MixedPrecision,
    OdeSolution,
    OperationCapability,
    OperationInfo,
    OpKind,
    OpSchema,
    OpSignature,
    PartialEvalResult,
    Primitive,
    PrimitiveCapability,
    PrimitiveDefinition,
    PrimitiveId,
    PrimitiveRegistry,
    PrimitiveRule,
    Producer,
    Program,
    ProgramEffect,
    Pullback,
    RematCost,
    RematPolicy,
    ResidualInfo,
    ResidualSchema,
    ResidualSource,
    ShapeConstraint,
    ShapeExpr,
    SparseDerivative,
    SparsityPattern,
    StatefulProgram,
    SymbolicProgram,
    TangentType,
    Tensor,
    TensorSpec,
    ValueInfo,
    ValueType,
    _complex_value_and_grad,
    _holomorphic_grad,
    _static_fori_loop,
    autocast,
    backward_many,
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
    fisher_operator,
    fisher_vector_product,
    gauss_newton_operator,
    gauss_newton_product,
    gradcheck,
    gradgradcheck,
    gradients,
    graph,
    hessian_expr,
    implicit_ridge,
    is_grad_enabled,
    jet,
    jet2,
    linearize_expr,
    make_ir,
    no_grad,
    ode_solve,
    parallel_backward,
    partial_eval,
    register_pytree_node,
    scan,
    sgd_step,
    sparse_hessian,
    sparse_jacobian,
    switch,
    unregister_pytree_node,
)
from ._rivet import (
    checkpoint as _checkpoint,
)
from ._rivet import (
    while_loop as _eager_while_loop,
)

jacobian = jacrev

__all__ = [
    "AbstractEvaluation",
    "AttrSchema",
    "AutogradError",
    "BackendRegistry",
    "CompiledProgram",
    "ComplexLinearization",
    "ComplexPullback",
    "CurvatureOperator",
    "DimExpr",
    "DonationBuffer",
    "ElementType",
    "Expr",
    "ExprLinearMap",
    "FrozenBuilder",
    "FrozenProgram",
    "Gradients",
    "Graph",
    "GraphNode",
    "HookHandle",
    "ImplicitOperator",
    "IrLinearization",
    "Jit",
    "JvpStats",
    "LinearBatchStats",
    "LinearMap",
    "Linearization",
    "LinearizedProgram",
    "LossScaler",
    "MixedPrecision",
    "OdeSolution",
    "OpKind",
    "OpSchema",
    "OpSignature",
    "OperationCapability",
    "OperationInfo",
    "PartialEvalResult",
    "Primitive",
    "PrimitiveCapability",
    "PrimitiveDefinition",
    "PrimitiveId",
    "PrimitiveRegistry",
    "PrimitiveRule",
    "Producer",
    "Program",
    "ProgramEffect",
    "Pullback",
    "RematCost",
    "RematPolicy",
    "ResidualInfo",
    "ResidualSchema",
    "ResidualSource",
    "ShapeConstraint",
    "ShapeExpr",
    "SparseDerivative",
    "SparsityPattern",
    "StatefulProgram",
    "SymbolicLinearization",
    "SymbolicProgram",
    "Tangent",
    "TangentType",
    "TensorSpec",
    "TreeSpec",
    "ValueInfo",
    "ValueType",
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
    "fisher_operator",
    "fisher_vector_product",
    "fori_loop",
    "gauss_newton_operator",
    "gauss_newton_product",
    "grad",
    "gradcheck",
    "gradgradcheck",
    "gradients",
    "graph",
    "hessian",
    "hessian_expr",
    "hessian_operator",
    "holomorphic_grad",
    "hvp",
    "implicit_ridge",
    "is_grad_enabled",
    "jacfwd",
    "jacobian",
    "jacobian_operator",
    "jacrev",
    "jet",
    "jet2",
    "jit",
    "jvp",
    "jvp_symbolic",
    "linear_transpose",
    "linearize",
    "linearize_expr",
    "linearize_symbolic",
    "make_ir",
    "no_grad",
    "ode_solve",
    "parallel_backward",
    "partial_eval",
    "register_pytree_node",
    "scan",
    "sgd_step",
    "sparse_hessian",
    "sparse_jacobian",
    "switch",
    "tree_flatten",
    "unregister_pytree_node",
    "value_and_grad",
    "vjp",
    "vmap",
    "while_loop",
]

if hasattr(_native, "CudaDevice"):
    CudaDonationBuffer = _native.CudaDonationBuffer
    CudaLinearMap = _native.CudaLinearMap
    CudaLinearizedProgram = _native.CudaLinearizedProgram
    CudaMesh = _native.CudaMesh
    CudaMeshProgram = _native.CudaMeshProgram
    CudaProgram = _native.CudaProgram
    __all__.extend(
        [
            "CudaDonationBuffer",
            "CudaLinearMap",
            "CudaLinearizedProgram",
            "CudaMesh",
            "CudaMeshProgram",
            "CudaProgram",
        ]
    )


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
    """Trace a symbolic index for Expr carries. Tensor bounds require max_steps."""
    if type(lower) is int and type(upper) is int and max_steps is None:
        return _static_fori_loop(lower, upper, body_fun, init_val)
    if max_steps is None:
        raise TypeError("tensor loop bounds require max_steps")
    if isinstance(init_val, Expr):
        return init_val._fori_loop(lower, upper, body_fun, max_steps)
    from ._rivet import _dynamic_fori_loop

    return _dynamic_fori_loop(lower, upper, body_fun, init_val, max_steps=max_steps)


def while_loop(cond_fun, body_fun, init_val, *, max_steps=None):
    """Run until the predicate is false. Omit max_steps for an unbounded loop."""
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


def checkpoint(f, x):
    """Retain a unary input and recompute its pure region during differentiation."""
    if isinstance(x, Expr):
        return x._checkpoint(f)
    return _checkpoint(f, x)
