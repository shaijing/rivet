"""Argument selection and container handling for Rust function transforms."""

from ._rivet import (
    Linearization,
    SymbolicLinearization,
    Tangent,
    Tensor,
    TreeSpec,
    _Argnums,
    _directional_derivative,
    _hessian,
    _hessian_operator,
    _hvp,
    _is_pytree_node,
    _jacfwd,
    _jacobian_operator,
    _jacrev,
    _jvp,
    _linearize,
    _linearize_symbolic,
    tree_flatten,
)

__all__ = [
    "Linearization",
    "SymbolicLinearization",
    "Tangent",
    "TreeSpec",
    "directional_derivative",
    "grad",
    "hessian",
    "hessian_operator",
    "hvp",
    "jacfwd",
    "jacobian_operator",
    "jacrev",
    "jvp",
    "jvp_symbolic",
    "linear_transpose",
    "linearize",
    "linearize_symbolic",
    "tree_flatten",
    "value_and_grad",
]


def _structured(value):
    return not isinstance(value, Tensor) and (
        isinstance(value, (tuple, list, dict)) or _is_pytree_node(value)
    )


def _positions(f, argnums):
    if not callable(f):
        raise TypeError("expected a callable")
    multiple = isinstance(argnums, tuple)
    positions = argnums if multiple else (argnums,)
    if any(type(i) is not int for i in positions):
        raise TypeError("argnums must be an integer or a tuple of integers")
    if any(i < 0 for i in positions):
        raise ValueError("argnums must contain nonnegative positions")
    return multiple, positions, _Argnums(positions)


def _bind(f, args, kwargs, positions, multiple):
    if any(i >= len(args) for i in positions):
        raise ValueError("argnums: argument position out of range")
    if not multiple and len(args) == 1 and not kwargs:
        return f, args[0]

    def bound(params):
        actual = list(args)
        for pos, t in zip(positions, params if multiple else (params,), strict=True):
            actual[pos] = t
        return f(*actual, **kwargs)

    params = tuple(args[i] for i in positions) if multiple else args[positions[0]]
    return bound, params


def _transform(f, argnums, with_value, has_aux):
    if type(has_aux) is not bool:
        raise TypeError("has_aux must be a bool")
    multiple, positions, selection = _positions(f, argnums)

    first = positions == (0,)

    def evaluate(*args, **kwargs):
        structured = (
            args and _structured(args[0])
            if first
            else any(i < len(args) and _structured(args[i]) for i in positions)
        )
        if structured:
            bound, params = _bind(f, args, kwargs, positions, multiple)
            leaves, spec = tree_flatten(params)
            if not leaves:
                raise ValueError("the selected parameters contain no Tensor leaves")

            def callback(*xs):
                return bound(spec.unflatten(xs))

            flat = _Argnums(tuple(range(len(leaves))))
            value, grads, aux = flat.evaluate(callback, tuple(leaves), {}, has_aux)
            grads = spec._gradients(grads)
        else:
            value, grads, aux = selection.evaluate(f, args, kwargs, has_aux)
            grads = tuple(grads) if multiple else grads[0]
        result = (value, grads) if with_value else grads
        if has_aux:
            return ((value, aux), grads) if with_value else (grads, aux)
        return result

    return evaluate


def grad(f, argnums=0, *, has_aux=False):
    """Differentiate a scalar Tensor function over positional parameter trees.

    Integer argnums selects one argument. A tuple requests gradients in the
    given order. With has_aux=True, f returns (loss, aux) and the transform
    returns (grads, aux). Static configuration gets None in gradient trees.
    """
    return _transform(f, argnums, False, has_aux)


def value_and_grad(f, argnums=0, *, has_aux=False):
    """Return (value, gradients) in one evaluation, or ((value, aux), grads)."""
    return _transform(f, argnums, True, has_aux)


def _matrix_transform(f, argnums, transform, chunk_size, *options):
    multiple, positions, _ = _positions(f, argnums)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    def evaluate(*args, **kwargs):
        bound, params = _bind(f, args, kwargs, positions, multiple)
        return transform(bound, params, chunk_size, *options)

    return evaluate


def jacrev(f, argnums=0, *, chunk_size=16):
    """Build a reverse-mode Jacobian with output axes before parameter axes."""
    return _matrix_transform(f, argnums, _jacrev, chunk_size)


def jacfwd(f, argnums=0, *, chunk_size=16):
    """Build a forward-mode Jacobian with output axes before parameter axes."""
    return _matrix_transform(f, argnums, _jacfwd, chunk_size)


def hessian(f, argnums=0, *, chunk_size=16, max_bytes=1 << 30):
    """Build output-major Hessian blocks for a Tensor or tree of outputs."""
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a nonnegative integer")
    return _matrix_transform(f, argnums, _hessian, chunk_size, max_bytes)


def _directional(transform, f, primals, tangents):
    if not callable(f):
        raise TypeError("expected a callable")
    if isinstance(primals, tuple):
        return transform(lambda xs: f(*xs), primals, tangents)
    return transform(f, primals, tangents)


def hvp(f, primals, tangents):
    """Apply the scalar Hessian without building it. Outer transforms can differentiate the direction.

    Use a tuple of primals and matching tuple of directions for multiple inputs.
    """
    result = _directional(_hvp, f, primals, tangents)
    if isinstance(primals, tuple) and len(primals) == 1:
        return result[0]
    return result


def jvp(f, primals, tangents):
    """Return (f(*primals), J tangents). Single inputs can be passed directly."""
    return _directional(_jvp, f, primals, tangents)


def directional_derivative(f, primals, *directions):
    """Contract one derivative of f per direction, preserving its output tree.

    Pass at least one direction. Each follows the same structure as the
    tangents of jvp. Tuple primals denote multiple positional arguments.
    """
    return _directional(_directional_derivative, f, primals, directions)


def _linear_map(transform, f, primals):
    if not callable(f):
        raise TypeError("expected a callable")
    if not primals:
        raise ValueError("expected at least one primal")
    return transform(lambda xs: f(*xs), primals)


def linearize(f, *primals):
    """Return the primal result and a reusable linear map at fixed primals."""
    return _linear_map(_linearize, f, primals)


def jacobian_operator(f, *primals):
    """Trace f once for matrix-free Jacobian products at fixed primals.

    Call the operator with one tangent tree per argument. Its transpose
    accepts one output cotangent tree and returns a tuple of input trees.
    """
    return _linear_map(_jacobian_operator, f, primals)


def hessian_operator(f, *primals):
    """Trace a scalar function once for matrix-free Hessian products.

    Call with one tangent tree per argument. Results match the input trees,
    unwrapped for a single argument. The transpose takes one cotangent tree
    matching the result and always returns a tuple.
    """
    return _linear_map(_hessian_operator, f, primals)


def linearize_symbolic(f, *primals):
    """Trace once and return the value and a reusable symbolic linear map.

    Pass a Tensor or Tangent.Zero for a floating leaf, Tangent.NoTangent
    for an integer leaf and None for static configuration. The transpose
    returns Tangent.Unused for disconnected floating inputs. Tangent.Unused
    can also be passed as a zero direction for a floating input.
    """
    return _linear_map(_linearize_symbolic, f, primals)


def jvp_symbolic(f, primals, tangents):
    """Apply a symbolic linearization, using the same argument convention as jvp."""
    if isinstance(primals, tuple):
        if not isinstance(tangents, tuple):
            raise TypeError("tuple primals require tuple tangents")
        value, push = linearize_symbolic(f, *primals)
        return value, push(*tangents)
    value, push = linearize_symbolic(f, primals)
    return value, push(tangents)


def linear_transpose(f, *primals):
    """Transpose a linear function after one trace on concrete primals.

    The result accepts a single output cotangent tree and returns a tuple
    with one cotangent tree for each positional input.
    """
    return linearize(f, *primals)[1].transpose
