"""First-order differentiation and thread-local recording controls."""

from ._rivet import (
    AutogradError,
    Pullback,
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


def grad(f):
    """Return a function computing the gradient of a scalar Tensor function."""
    if not callable(f):
        raise TypeError("grad expects a callable")

    def derivative(x):
        _, pullback = vjp(f, x)
        return pullback.apply_scalar()

    return derivative


def value_and_grad(f):
    """Return a function computing (value, gradient) from a single forward pass."""
    if not callable(f):
        raise TypeError("value_and_grad expects a callable")

    def evaluate(x):
        value, pullback = vjp(f, x)
        return value, pullback.apply_scalar()

    return evaluate
