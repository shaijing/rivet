"""First-order differentiation and thread-local recording controls."""

from ._rivet import (
    AutogradError,
    Pullback,
    _Argnums,
    enable_grad,
    is_grad_enabled,
    no_grad,
    vjp,
)

__all__ = [
    "AutogradError",
    "Pullback",
    "enable_grad",
    "grad",
    "is_grad_enabled",
    "no_grad",
    "value_and_grad",
    "vjp",
]


def _transform(f, argnums, with_value):
    if not callable(f):
        raise TypeError("expected a callable")
    multiple = isinstance(argnums, tuple)
    positions = argnums if multiple else (argnums,)
    if any(type(i) is not int for i in positions):
        raise TypeError("argnums must be an integer or a tuple of integers")
    if any(i < 0 for i in positions):
        raise ValueError("argnums must contain nonnegative positions")
    selection = _Argnums(positions)

    def evaluate(*args, **kwargs):
        value, grads = selection.evaluate(f, args, kwargs)
        result = tuple(grads) if multiple else grads[0]
        return (value, result) if with_value else result

    return evaluate


def grad(f, argnums=0):
    """Differentiate a scalar Tensor function with respect to positional inputs.

    An integer selects one Tensor. A tuple selects a tuple of gradients in
    the requested order. Positions are nonnegative and must be distinct.
    """
    return _transform(f, argnums, False)


def value_and_grad(f, argnums=0):
    """Compute (value, gradients) in one forward and one reverse traversal."""
    return _transform(f, argnums, True)
