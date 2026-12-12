"""Eager dynamic bounds and data-dependent paths with finite tape budgets."""

import pytest

from rivet import Tensor
from rivet.autograd import (
    fori_loop,
    grad,
    is_grad_enabled,
    jvp,
    vjp,
    while_loop,
)


@pytest.mark.parametrize("kind", ["fori", "while"])
def test_dynamic_jax_jvp_and_reverse_boundary(kind):
    jax = pytest.importorskip("jax")

    def reference(x, n):
        if kind == "fori":
            return jax.lax.fori_loop(0, n, lambda i, t: t * 2.0 + i, x)
        return jax.lax.while_loop(lambda t: t < n, lambda t: t * 2.0, x)

    def run(x, n):
        if kind == "fori":
            return fori_loop(0, n, lambda i, t: t * 2.0 + i, x, max_steps=5)
        return while_loop(
            lambda t: t.lt_scalar(n.item()), lambda t: t * 2.0, x, max_steps=5
        )

    with jax.enable_x64():
        # Keep n a runtime argument. A Python literal can turn a fori_loop
        # into a scan and change JAX's reverse-mode support.
        x = jax.numpy.asarray(1.0)
        n = jax.numpy.asarray(5)
        forward = jax.jit(
            lambda a, b: jax.jvp(lambda t: reference(t, b), (a,), (2.0 * a,))
        )
        value, direction = forward(x, n)
        with pytest.raises(ValueError, match="Reverse-mode differentiation"):
            jax.jit(jax.grad(reference))(x, n)

    bound = Tensor(5, dtype="int64")

    def f(t):
        return run(t, bound)

    primal, tangent = jvp(f, Tensor(1.0), Tensor(2.0))
    assert primal.item() == float(value)
    assert tangent.item() == float(direction)
    # Rivet retains the bounded, executed path for its additional VJP.
    assert grad(f)(Tensor(1.0)).item() == float(direction) / 2


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_condition_is_discrete_and_body_capture_keeps_history(dtype):
    calls = []

    def condition(t):
        assert not is_grad_enabled() and not t.requires_grad
        calls.append(t.item())
        return t.item() < 5.0

    def f(x, scale):
        return while_loop(condition, lambda t: t * scale, x, max_steps=3)

    args = Tensor(1.0, dtype=dtype), Tensor(2.0, dtype=dtype)
    y, pull = vjp(f, *args)
    assert y.item() == 8
    for seed in (1.0, -2.0, 0.0):
        dx, ds = pull(Tensor(seed, dtype=dtype))
        assert dx.item() == 8 * seed and ds.item() == 12 * seed
    assert calls == [1, 2, 4, 8]
    assert grad(grad(f, 0), 1)(*args).item() == 12
    assert grad(grad(f, 1), 1)(*args).item() == 12


def test_runtime_bounds_and_carry_validation():
    x = Tensor(1.0)
    seen = []

    def body(i, t):
        seen.append(i)
        return t * 2.0

    low = Tensor(-2, dtype="int32")
    high = Tensor(1, dtype="int64")
    assert fori_loop(high, low, body, x, max_steps=0).item() == 1
    with pytest.raises(ValueError, match="max_steps"):
        fori_loop(low, high, body, x, max_steps=2)
    with pytest.raises(TypeError, match="max_steps"):
        fori_loop(low, high, body, x)
    for bound in [Tensor([1], dtype="int64"), Tensor(2.0)]:
        with pytest.raises(ValueError, match="rank-zero integer"):
            fori_loop(0, bound, body, x, max_steps=2)
    assert not seen
    assert fori_loop(low, high, body, x, max_steps=3).item() == 8
    assert seen == [-2, -1, 0]
    with pytest.raises(ValueError, match="shape"):
        fori_loop(0, high, lambda i, t: t.unsqueeze(0), x, max_steps=1)
    with pytest.raises(ValueError, match="dtype"):
        while_loop(
            lambda _: True, lambda _: Tensor(1.0, dtype="float32"), x, max_steps=1
        )
    with pytest.raises(TypeError, match="condition"):
        while_loop(lambda _: [True], lambda t: t, x, max_steps=1)
    with pytest.raises(ValueError):
        while_loop(lambda _: Tensor([1.0]), lambda t: t, x, max_steps=1)


def test_budget_and_callback_failures_leave_gradients_unchanged():
    x = Tensor(2.0).require_grad()
    x.square().backward()
    calls = []

    def body(t):
        calls.append(1)
        return t.square()

    def fail(_):
        raise LookupError("dynamic callback failed")

    assert while_loop(lambda _: False, body, x, max_steps=0).same_storage(x)
    with pytest.raises(ValueError, match="max_steps"):
        while_loop(lambda _: True, body, x, max_steps=2)
    assert len(calls) == 2
    for cond, step in ((fail, body), (lambda _: True, fail)):
        with pytest.raises(LookupError, match="dynamic callback failed"):
            while_loop(cond, step, x, max_steps=1)
        assert is_grad_enabled() and x.grad.item() == 4
    while_loop(lambda t: t.item() < 3, body, x, max_steps=1).backward()
    assert x.grad.item() == 8
