"""Isolation of Python callbacks, leaf accumulation and reusable Rust pullbacks."""

import gc
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    grad,
    is_grad_enabled,
    no_grad,
    value_and_grad,
    vjp,
)


def energy(t):
    return t.square().sum()


def test_captured_leaf_is_a_constant_even_when_it_aliases_the_input():
    x = Tensor([2.0, -3.0]).require_grad()
    x.sum().backward()
    derivative = grad(lambda t: (t * x).sum())
    expected = x.detach().numpy()
    np.testing.assert_array_equal(derivative(x).numpy(), expected)
    np.testing.assert_array_equal(grad(lambda _: energy(x))(x).numpy(), [0, 0])
    np.testing.assert_array_equal(x.grad.numpy(), [1, 1])


def test_callback_exceptions_and_outer_no_grad():
    x = Tensor([3.0]).require_grad()
    error = LookupError("callback failed")

    def fail(t):
        assert is_grad_enabled() and t.is_leaf
        raise error

    with no_grad():
        with pytest.raises(LookupError) as caught:
            value_and_grad(fail)(x)
        assert caught.value is error
        assert traceback.extract_tb(error.__traceback__)[-1].name == "fail"
        assert not is_grad_enabled()
        np.testing.assert_array_equal(grad(energy)(x).numpy(), [6.0])
        assert not is_grad_enabled()

    def stop(t):
        with no_grad():
            return energy(t)

    assert is_grad_enabled()
    np.testing.assert_array_equal(grad(stop)(x).numpy(), [0.0])
    assert x.grad is None


def test_callback_contract_and_recovery_after_nested_differentiation():
    x = Tensor([3.0]).require_grad()
    with pytest.raises(TypeError):
        grad(1)
    with pytest.raises(TypeError):
        value_and_grad(None)
    with pytest.raises(TypeError):
        grad(lambda _: 4.0)(x)
    with pytest.raises(AutogradError) as caught:
        x.detach().backward(Tensor.ones((1,)))
    assert caught.value.kind == "NoGraph"
    derivative = grad(energy)
    _, pullback = vjp(energy, x)

    def recursive_backward(t):
        energy(t).backward()
        return energy(t)

    with pytest.raises(AutogradError) as caught:
        grad(grad(derivative))(x)
    assert caught.value.kind == "SeedMismatch"
    for transform in (
        grad(recursive_backward),
        grad(lambda t: pullback.apply_scalar().sum()),
    ):
        with pytest.raises(AutogradError) as caught:
            transform(x)
        assert caught.value.kind == "HigherOrderUnsupported"
        assert is_grad_enabled() and x.grad is None
        np.testing.assert_array_equal(derivative(x).numpy(), [6.0])


def test_seed_validation_and_reuse_after_failure():
    x = Tensor([1.0], dtype="float64").require_grad()
    with pytest.raises(AutogradError) as caught:
        grad(lambda t: t)(x)
    assert caught.value.kind == "SeedMismatch"
    _, pullback = vjp(lambda t: t, x)
    for bad in [Tensor.ones(()), Tensor.ones((1,), dtype="float32")]:
        with pytest.raises(AutogradError) as caught:
            pullback(bad)
        assert caught.value.kind == "SeedMismatch"
    np.testing.assert_array_equal(pullback(Tensor([2.0])).numpy(), [2.0])
    x.backward(Tensor([3.0]))
    with pytest.raises(AutogradError):
        x.backward()
    np.testing.assert_array_equal(x.grad.numpy(), [3.0])


def test_pullback_releases_callable_and_is_safe_to_share():
    class Forward:
        def __call__(self, x):
            return x.square()

    forward = Forward()
    reference = weakref.ref(forward)
    _, pullback = vjp(forward, Tensor([3.0]))
    del forward
    gc.collect()
    assert reference() is None
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(pullback, [Tensor([float(i)]) for i in range(16)]))
    assert [t.numpy()[0] for t in results] == [6 * i for i in range(16)]


def test_concurrent_backwards_and_empty_gradients():
    x = Tensor([2.0, -3.0]).require_grad()
    y = energy(x)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: y.backward(retain_graph=True), range(16)))
    np.testing.assert_array_equal(x.grad.numpy(), [64.0, -96.0])
    empty = Tensor.zeros((2, 0), dtype="float64")
    dx = grad(energy)(empty)
    assert dx.shape == (2, 0) and dx.dtype == empty.dtype


def test_escaped_temporary_graph_rejects_backward_on_another_thread():
    x = Tensor([2.0]).require_grad()
    escaped = []

    def capture(t):
        escaped.extend([t, t * x])
        return t.sum()

    np.testing.assert_array_equal(grad(capture)(x).numpy(), [1.0])
    with ThreadPoolExecutor(max_workers=1) as pool:
        for t in escaped:
            for operation in (grad(energy), lambda v: energy(v).backward()):
                with pytest.raises(AutogradError) as caught:
                    pool.submit(operation, t).result()
                assert caught.value.kind == "HigherOrderUnsupported"
    assert x.grad is None
    np.testing.assert_array_equal(grad(energy)(x).numpy(), [4.0])


def polynomial(x):
    square = x * x
    return square * x + square


def test_strided_vjp_matches_directional_difference():
    rng = np.random.default_rng(13)
    x, direction, seed = [rng.normal(size=(3, 4)).T for _ in range(3)]

    def strided(array):
        return Tensor.from_numpy(array.T).transpose(0, 1)

    _, pullback = vjp(polynomial, strided(x))
    dx = pullback(strided(seed)).numpy()
    for h in [1e-5, 1e-6]:
        difference = (polynomial(x + h * direction) - polynomial(x - h * direction)) / (
            2 * h
        )
        np.testing.assert_allclose(
            np.vdot(dx, direction), np.vdot(difference, seed), rtol=1e-5, atol=1e-7
        )


def test_grad_and_vjp_match_jax():
    jax = pytest.importorskip("jax")
    enable_x64 = (
        jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    )
    with enable_x64():
        x = np.array([1.25, -0.5, 2.0])
        seed = np.array([0.0, 2.0, -1.5])
        expected_y, expected_pullback = jax.vjp(polynomial, x)
        y, pullback = vjp(polynomial, Tensor.from_numpy(x))
        (expected_dx,) = expected_pullback(seed)
        np.testing.assert_allclose(y.numpy(), expected_y)
        np.testing.assert_allclose(
            pullback(Tensor.from_numpy(seed)).numpy(), expected_dx
        )

        def loss(t):
            return polynomial(t).sum()

        np.testing.assert_allclose(
            grad(loss)(Tensor.from_numpy(x)).numpy(), jax.grad(loss)(x)
        )
