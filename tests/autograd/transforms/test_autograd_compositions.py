"""Compose every ordered pair and triple of the scalar transform adapters."""

from itertools import product

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    grad,
    hessian,
    hvp,
    jacfwd,
    jacrev,
    jvp,
    linearize,
    value_and_grad,
    vjp,
)

TRANSFORMS = (grad, value_and_grad, jvp, vjp, linearize, jacfwd, jacrev, hessian, hvp)


def wrap(op, fn):
    if op is value_and_grad:

        def both(t):
            y, dy = value_and_grad(fn)(t)
            return y + dy

        return both
    if op is jvp:
        return lambda t: jvp(fn, t, 2 * t)[1]
    if op is vjp:
        return lambda t: vjp(fn, t)[1](t.square())
    if op is linearize:
        return lambda t: linearize(fn, t)[1](-t)
    if op is hvp:
        return lambda t: hvp(fn, t, t.square())
    return op(fn)


def polynomial(ops, x):
    # Act directly on monomials. The direction and seed depend on the
    # evaluation point and must therefore participate in later derivatives.
    terms = [(1, 7)]
    for op in ops:
        result = []
        for c, n in terms:
            if op is value_and_grad:
                result.extend(((c, n), (n * c, n - 1)))
            elif op is jvp:
                result.append((2 * n * c, n))
            elif op is vjp:
                result.append((n * c, n + 1))
            elif op is linearize:
                result.append((-n * c, n))
            elif op is hessian:
                result.append((n * (n - 1) * c, n - 2))
            elif op is hvp:
                result.append((n * (n - 1) * c, n))
            else:
                result.append((n * c, n - 1))
        terms = result
    return sum(c * x**n for c, n in terms)


@pytest.mark.parametrize("outer", TRANSFORMS)
@pytest.mark.parametrize("depth", [2, 3])
def test_ordered_scalar_compositions(outer, depth):
    point = 1.25
    x = Tensor(point, dtype="float64").require_grad()
    for inner in product(TRANSFORMS, repeat=depth - 1):
        calls = []

        def base(t, calls=calls):
            calls.append(1)
            return t**7

        ops = (*inner, outer)
        labels = tuple(op.__name__ for op in ops)
        fn = base
        for op in ops:
            fn = wrap(op, fn)
        try:
            actual = fn(x)
        except Exception as exc:
            exc.add_note(f"inner to outer: {labels}")
            raise
        assert calls == [1], labels
        assert actual.dtype == x.dtype and actual.shape == (), labels
        assert not actual.requires_grad and x.grad is None, labels
        assert actual.item() == pytest.approx(polynomial(ops, point), rel=2e-13), labels


def test_captured_parameter_seed_and_direction_survive_nested_maps():
    a = np.arange(1.0, 7.0).reshape(3, 2)
    x = Tensor.from_numpy(a).t()
    p = Tensor([2.0, -1.0, 0.5], dtype=x.dtype)
    d = Tensor.from_numpy(a - 2).t()
    s = Tensor.from_numpy(3 - a).t()
    calls = []

    def objective(t, weight, direction, seed):
        def model(z):
            calls.append(1)
            return weight * z**3

        def push(z):
            return linearize(model, z)[1](direction)

        return vjp(push, t)[1](seed).sum()

    gradients = grad(objective, (0, 1, 2, 3))(x, p, d, s)
    assert calls == [1]
    t, w, u, v = (value.numpy() for value in (x, p, d, s))
    # The scalar is sum(6 * seed * weight * direction * t).
    expected = (6 * w * u * v, (6 * t * u * v).sum(0), 6 * t * w * v, 6 * t * w * u)
    for got, want in zip(gradients, expected, strict=True):
        np.testing.assert_array_equal(got.numpy(), want, strict=True)
    block = jacfwd(grad(objective, 3), 2, chunk_size=2)(x, p, d, s)
    assert calls == [1, 1]
    np.testing.assert_array_equal(
        block.numpy(), np.diag((6 * t * w).ravel()).reshape(2, 3, 2, 3), strict=True
    )


def test_rectangular_nested_jacobians_and_directional_curvature():
    a = np.array([[0.5, -2, 3], [2, -1, 1]])
    matrix = Tensor.from_numpy(a.T.copy()).t()
    x = Tensor([-2.0, 1.5, 3.0], dtype=matrix.dtype)
    d = Tensor([4.0, 0.5, -1.0], dtype=matrix.dtype)
    v = Tensor([0.5, 1.5, 2.0], dtype=matrix.dtype)
    calls = []

    def f(t):
        calls.append(1)
        return (matrix @ t) ** 3

    for outer, inner in ((jacfwd, jacrev), (jacrev, jacfwd)):
        second = outer(inner(f, chunk_size=1), chunk_size=2)
        actual = grad(lambda t, second=second: second(t).sum())(x)
        np.testing.assert_array_equal(actual.numpy(), 6 * a.T @ (a.sum(1) ** 2))
    assert calls == [1, 1]

    def action(t):
        return hvp(lambda z: (z**4).sum(), t, d)

    mixed = jvp(jacrev(action), x, v)[1]
    np.testing.assert_array_equal(mixed.numpy(), np.diag(24 * d.numpy() * v.numpy()))


def test_cached_pullback_with_an_ancestor_seed():
    x = Tensor(2.0, dtype="float64")
    _, pull = vjp(Tensor.square, x)

    def f(a):
        return grad(lambda b: pull(a) * b)(a)

    assert grad(f)(x).item() == 4
