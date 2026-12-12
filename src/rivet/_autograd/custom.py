"""Register pure callables for Rust-managed custom derivative nodes."""

from contextvars import ContextVar
from functools import partial, update_wrapper
from types import MethodDescriptorType

from .._rivet import (
    Expr,
    Tensor,
    _custom_jvp,
    _custom_staged,
    _custom_vjp,
    is_grad_enabled,
)

_active = ContextVar("rivet_custom_rule", default=())


def _call_rule(key, callback, *args):
    # A rule may call the decorated function to obtain the ordinary primal.
    token = _active.set((*_active.get(), key))
    try:
        return callback(*args)
    finally:
        _active.reset(token)


def _symbolic_function(f):
    if isinstance(f, MethodDescriptorType) and f.__objclass__ is Tensor:
        return getattr(Expr, f.__name__, f)
    return f


class _Function:
    def __init__(self, function):
        if not callable(function):
            raise TypeError("expected a callable")
        update_wrapper(self, function, updated=())
        self.fun = function
        self._key = object()
        self._rule = None
        self._staged = None

    def __call__(self, *args):
        if not args or any(not isinstance(x, (Tensor, Expr)) for x in args):
            raise TypeError("custom derivatives require positional Tensor inputs")
        if any(isinstance(x, Expr) for x in args):
            if self._key in _active.get():
                return _symbolic_function(self.fun)(*args)
            if self._staged is None:
                raise ValueError("register a derivative rule before tracing")
            return self._staged(args)
        if (
            self._key in _active.get()
            or not is_grad_enabled()
            or not any(x.requires_grad for x in args)
        ):
            return self.fun(*args)
        if self._rule is None:
            raise ValueError("register a derivative rule before tracing")
        return self._rule(args)


class custom_vjp(_Function):
    """Decorate a Tensor function and register a reverse rule with defvjp."""

    def defvjp(self, forward, backward, *, supports_higher_order=False):
        """forward(*args) returns (output, saved), backward(saved, seed) input gradients."""
        if not callable(forward) or not callable(backward):
            raise TypeError("expected callable forward and backward rules")
        if type(supports_higher_order) is not bool:
            raise TypeError("supports_higher_order must be a bool")
        self._staged = partial(
            _custom_staged,
            partial(_call_rule, self._key, forward),
            backward,
            supports_higher_order,
            reverse=True,
        )
        self._rule = partial(
            _custom_vjp,
            partial(_call_rule, self._key, forward),
            backward,
            supports_higher_order,
        )


class custom_jvp(_Function):
    """Decorate a Tensor function with a linear tangent rule and its transpose."""

    def defjvp(self, rule):
        """rule(primals, tangents) returns (output, tangent_output)."""
        if not callable(rule):
            raise TypeError("expected a callable tangent rule")
        self._staged = partial(
            _custom_staged,
            _symbolic_function(self.fun),
            partial(_call_rule, self._key, rule),
            True,
            reverse=False,
        )
        self._rule = partial(
            _custom_jvp, self.fun, partial(_call_rule, self._key, rule)
        )
        return rule
