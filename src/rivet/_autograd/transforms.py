"""Argument selection and container handling for Rust function transforms."""

from inspect import Parameter, signature

from .._rivet import (
    ExprLinearMap,
    Linearization,
    LinearMap,
    SymbolicLinearization,
    Tangent,
    Tensor,
    TreeSpec,
    _Argnums,
    _directional_derivative,
    _empty_value_and_grad,
    _expr_linearize,
    _expr_value_and_grad,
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
    _split_aux,
    _tracing_ir,
    tree_flatten,
)
from .._rivet import vjp as _vjp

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
    "vjp",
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


def _keyword_arguments(f, args, kwargs, positions):
    """Expose selected keywords to the positional Rust argument selector."""
    sig = signature(f)
    sig.bind(*args, **kwargs)
    names = []
    for p in sig.parameters.values():
        if p.kind is Parameter.VAR_POSITIONAL:
            # Extra positional values occupy their ordinary call positions.
            names.extend([None] * (len(args) - len(names)))
        elif p.kind is not Parameter.VAR_KEYWORD:
            names.append(p.name)
    selected = {}
    for i in positions:
        if i < len(args):
            continue
        if i >= len(names) or names[i] not in kwargs:
            raise ValueError("argnums: argument position out of range or not supplied")
        selected[i] = names[i]

    # Gaps from omitted defaults keep their declaration positions. Pass only
    # explicitly selected values through Rust, preserving opaque kwargs.
    slots = [None] * (max(selected) + 1 - len(args))
    for i, name in selected.items():
        slots[i - len(args)] = kwargs[name]

    def positional(*values):
        named = kwargs.copy()
        for i, name in selected.items():
            named[name] = values[i]
        return f(*values[: len(args)], **named)

    return positional, args + tuple(slots), {}


def _check_aux(has_aux):
    if type(has_aux) is not bool:
        raise TypeError("has_aux must be a bool")


class _Auxiliary:
    """Capture one detached auxiliary tree during the ordinary primal trace."""

    __slots__ = ("aux", "f")

    def __init__(self, f):
        if not callable(f):
            raise TypeError("expected a callable")
        self.f = f

    def __call__(self, *args):
        value, self.aux = _split_aux(self.f(*args))
        return value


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
    _check_aux(has_aux)
    multiple, positions, selection = _positions(f, argnums)

    first = positions == (0,)
    last = max(positions)

    def evaluate(*args, **kwargs):
        fn = f
        if kwargs and last >= len(args):
            fn, args, kwargs = _keyword_arguments(f, args, kwargs, positions)
        if _tracing_ir():
            bound, params = _bind(fn, args, kwargs, positions, multiple)
            value, grads, aux = _expr_value_and_grad(bound, params, has_aux)
            result = (value, grads) if with_value else grads
            if has_aux:
                return ((value, aux), grads) if with_value else (grads, aux)
            return result
        structured = (
            args and _structured(args[0])
            if first
            else any(i < len(args) and _structured(args[i]) for i in positions)
        )
        if structured:
            bound, params = _bind(fn, args, kwargs, positions, multiple)
            leaves, spec = tree_flatten(params)
            if not leaves:
                value, grads, aux = _empty_value_and_grad(bound, params, has_aux)
            else:

                def callback(*xs):
                    return bound(spec.unflatten(xs))

                flat = _Argnums(tuple(range(len(leaves))))
                value, grads, aux = flat.evaluate(callback, tuple(leaves), {}, has_aux)
                grads = spec._gradients(grads)
        else:
            value, grads, aux = selection.evaluate(fn, args, kwargs, has_aux)
            grads = tuple(grads) if multiple else grads[0]
        result = (value, grads) if with_value else grads
        if has_aux:
            return ((value, aux), grads) if with_value else (grads, aux)
        return result

    # Nested transforms resolve the original parameter declarations too.
    evaluate.__wrapped__ = f
    return evaluate


def grad(f, argnums=0, *, has_aux=False):
    """Differentiate a scalar Tensor function over selected parameter trees.

    Integer argnums selects one argument. A tuple requests gradients in the
    given order. Supplied keyword arguments use declaration order, including
    keyword-only parameters after positional arguments. With has_aux=True,
    f returns (loss, aux) and the transform returns (grads, aux). Static
    configuration gets None in gradient trees.
    """
    return _transform(f, argnums, False, has_aux)


def value_and_grad(f, argnums=0, *, has_aux=False):
    """Return (value, gradients) in one evaluation, or ((value, aux), grads)."""
    return _transform(f, argnums, True, has_aux)


def _matrix_transform(f, argnums, transform, chunk_size, has_aux, *options):
    _check_aux(has_aux)
    multiple, positions, _ = _positions(f, argnums)
    last = max(positions)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    def evaluate(*args, **kwargs):
        fn = f
        if kwargs and last >= len(args):
            fn, args, kwargs = _keyword_arguments(f, args, kwargs, positions)
        bound, params = _bind(fn, args, kwargs, positions, multiple)
        if _tracing_ir():
            _, push, aux = _expr_linearize(bound, params, False, has_aux)
            if transform is _hessian:
                blocks = push._hessian(chunk_size, *options)
            else:
                blocks = push.jacobian(
                    reverse=transform is _jacrev, chunk_size=chunk_size
                )
            return (blocks, aux) if has_aux else blocks
        if has_aux:
            primary = _Auxiliary(bound)
            blocks = transform(primary, params, chunk_size, *options)
            return blocks, primary.aux
        return transform(bound, params, chunk_size, *options)

    evaluate.__wrapped__ = f
    return evaluate


def jacrev(f, argnums=0, *, chunk_size=16, has_aux=False):
    """Build a reverse Jacobian. With has_aux=True return (blocks, aux)."""
    return _matrix_transform(f, argnums, _jacrev, chunk_size, has_aux)


def jacfwd(f, argnums=0, *, chunk_size=16, has_aux=False):
    """Build a forward Jacobian. With has_aux=True return (blocks, aux)."""
    return _matrix_transform(f, argnums, _jacfwd, chunk_size, has_aux)


def hessian(f, argnums=0, *, chunk_size=16, max_bytes=1 << 30, has_aux=False):
    """Build output-major Hessian blocks, optionally paired with detached aux."""
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a nonnegative integer")
    return _matrix_transform(f, argnums, _hessian, chunk_size, has_aux, max_bytes)


def vjp(f, x, *args, has_aux=False):
    """Return (value, pullback), appending detached aux when has_aux=True."""
    _check_aux(has_aux)
    if _tracing_ir():
        value, push, aux = _expr_linearize(
            f, (x, *args) if args else x, bool(args), has_aux
        )
        result = (value, push.transpose())
        return (*result, aux) if has_aux else result
    if not has_aux:
        return _vjp(f, x, *args)
    primary = _Auxiliary(f)
    value, pullback = _vjp(primary, x, *args)
    return value, pullback, primary.aux


def _directional(transform, f, primals, tangents):
    if not callable(f):
        raise TypeError("expected a callable")
    if isinstance(primals, tuple):
        return transform(lambda xs: f(*xs), primals, tangents)
    return transform(f, primals, tangents)


def hvp(f, primals, tangents, *, has_aux=False):
    """Apply the scalar Hessian without building it. Outer transforms can differentiate the direction.

    Use a tuple of primals and matching tuple of directions for multiple inputs.
    With has_aux=True return (product, detached auxiliary tree).
    """
    _check_aux(has_aux)
    primary = _Auxiliary(f) if has_aux else f
    if _tracing_ir():
        _, mapping, aux = _expr_linearize(
            f, primals, isinstance(primals, tuple), has_aux
        )
        result = mapping._hvp(tangents)
        if isinstance(primals, tuple) and len(primals) == 1:
            result = result[0]
        return (result, aux) if has_aux else result
    result = _directional(_hvp, primary, primals, tangents)
    if isinstance(primals, tuple) and len(primals) == 1:
        result = result[0]
    return (result, primary.aux) if has_aux else result


def jvp(f, primals, tangents, *, has_aux=False):
    """Return (value, tangent), appending detached aux when has_aux=True."""
    _check_aux(has_aux)
    if _tracing_ir():
        multiple = isinstance(primals, tuple)
        if multiple and not isinstance(tangents, tuple):
            raise TypeError("tuple primals require tuple tangents")
        value, push, aux = _expr_linearize(f, primals, multiple, has_aux)
        tangent = push(*tangents) if multiple else push(tangents)
        return (value, tangent, aux) if has_aux else (value, tangent)
    if not has_aux:
        return _directional(_jvp, f, primals, tangents)
    primary = _Auxiliary(f)
    value, tangent = _directional(_jvp, primary, primals, tangents)
    return value, tangent, primary.aux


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


def linearize(f, *primals, has_aux=False):
    """Return (value, pushforward), appending detached aux when has_aux=True."""
    _check_aux(has_aux)
    if _tracing_ir():
        value, push, aux = _expr_linearize(f, primals, True, has_aux)
        return (value, push, aux) if has_aux else (value, push)
    if not has_aux:
        return _linear_map(_linearize, f, primals)
    primary = _Auxiliary(f)
    value, push = _linear_map(_linearize, primary, primals)
    return value, push, primary.aux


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
    if isinstance(f, Linearization) and not primals:
        return f.verified().transpose()
    if isinstance(f, (LinearMap, ExprLinearMap)):
        if primals:
            raise TypeError("a verified map already has a bound environment")
        return f.transpose()
    if not primals:
        raise TypeError(
            "expected a verified map or a linear callable with input examples"
        )
    _, linear = linearize(f, *primals)
    if isinstance(linear, ExprLinearMap):
        return linear._checked_transpose()
    linear._check_linear()
    return linear.transpose
