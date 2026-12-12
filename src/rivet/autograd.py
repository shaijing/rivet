"""Reverse-mode differentiation and thread-local recording controls."""

from ._rivet import (
    AutogradError,
    Gradients,
    Pullback,
    _Argnums,
    backward_many,
    enable_grad,
    gradients,
    is_grad_enabled,
    no_grad,
    vjp,
)

__all__ = [
    "AutogradError",
    "Gradients",
    "Pullback",
    "backward_many",
    "enable_grad",
    "grad",
    "gradients",
    "is_grad_enabled",
    "no_grad",
    "value_and_grad",
    "vjp",
]


def _transform(f, argnums, with_value, has_aux):
    if type(has_aux) is not bool:
        raise TypeError("has_aux must be a bool")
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
        value, grads, aux = selection.evaluate(f, args, kwargs, has_aux)
        result = tuple(grads) if multiple else grads[0]
        if has_aux:
            return ((value, aux), result) if with_value else (result, aux)
        return (value, result) if with_value else result

    return evaluate


def grad(f, argnums=0, *, has_aux=False):
    """Differentiate a scalar Tensor function with respect to positional inputs.

    An integer selects one Tensor. A tuple selects a tuple of gradients in
    the requested order. Positions are nonnegative and must be distinct.
    With has_aux=True, f returns (loss, aux) and the result is (grads, aux).
    """
    return _transform(f, argnums, False, has_aux)


def value_and_grad(f, argnums=0, *, has_aux=False):
    """Compute (value, gradients) in one forward and one reverse traversal.

    With has_aux=True return ((loss, aux), gradients). Only loss is
    differentiated. Tensor leaves of aux have their history removed.
    """
    return _transform(f, argnums, True, has_aux)
