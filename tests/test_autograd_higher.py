"""Nested transforms preserve outer dependencies and reject unrelated histories."""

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


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scalar_second_derivatives(dtype):
    x = Tensor(2.0, dtype=dtype).require_grad()
    x.backward()
    for f, expected in [
        (lambda t: t * t * t, 12.0),
        (lambda t: 7 * t - 1, 0.0),
        (lambda t: t.detach() * t, 0.0),
        (lambda t: t.log(), -0.25),
        (lambda t: 1.0 / t, 0.25),
        (lambda t: t.square().exp(), 18 * np.exp(4.0)),
        (lambda t: t.exp().log(), 0.0),
        (lambda t: t.relu().square(), 2.0),
    ]:
        with no_grad():
            result = grad(grad(f))(x)
        assert not result.requires_grad
        np.testing.assert_allclose(
            result.item(),
            expected,
            rtol=2e-5 if dtype == "float32" else 1e-10,
            atol=1e-6 if dtype == "float32" else 1e-10,
        )
    assert x.grad.item() == 1


def test_mixed_partial_captures_and_value_preserve_outer_history():
    x, y = Tensor(2.0), Tensor(3.0)
    first = grad(lambda a, b: a.square() * b, 0)
    db, da = grad(first, (1, 0))(x, y)
    assert (db.item(), da.item()) == (4, 6)
    assert grad(lambda t: grad(lambda z: z * t)(t))(x).item() == 1

    def combined(t):
        val, dx = value_and_grad(lambda z: z.square() * z)(t)
        return val + dx

    assert grad(combined)(x).item() == 24
    assert grad(lambda t: grad(lambda a, b: a * b, 0)(t, t))(x).item() == 1
    assert grad(lambda t: grad(lambda z: z.square())(t.square()))(x).item() == 8


def test_softmax_hessian_vector_matches_finite_difference():
    rng = np.random.default_rng(523)
    x = Tensor.from_numpy(rng.normal(size=(3, 4))).transpose(0, 1)
    v = Tensor.from_numpy(rng.normal(size=x.shape))
    weights = Tensor.from_numpy(rng.normal(size=(3,)))

    def energy(t):
        return ((t * weights).softmax(-1).square()).sum()

    df = grad(energy)
    hv = grad(lambda t: (df(t) * v).sum())(x)
    for h in [1e-5, 1e-6]:
        expected = (df(x + h * v) - df(x - h * v)) / (2 * h)
        np.testing.assert_allclose(hv.numpy(), expected.numpy(), rtol=1e-5, atol=1e-7)


def test_nested_vjp_seed_and_escaped_pullback():
    x = Tensor(2.0)
    escaped = []

    def f(t):
        _, pb = vjp(lambda z: z.square(), t)
        escaped.append(pb)
        return pb(t)

    assert grad(f)(x).item() == 8
    with pytest.raises(AutogradError) as exc:
        escaped[0].apply_scalar()
    assert exc.value.kind == "HigherOrderUnsupported"


def test_scope_recovery_and_thread_isolation():
    x = Tensor(2.0)

    def cube(t):
        return t.square() * t

    d2 = grad(grad(cube))
    assert grad(d2)(x).item() == 6

    def bad(t):
        raise LookupError("inner")

    with no_grad(), pytest.raises(LookupError, match="inner"):
        grad(grad(bad))(x)
    assert is_grad_enabled()
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert [r.item() for r in pool.map(d2, [x] * 24)] == [12.0] * 24


@pytest.mark.parametrize(
    "fn",
    [
        lambda t: t[:, 1:].sum(),
        lambda t: t.layer_norm(3).sum(),
        lambda t: t.rfft().sum(),
        lambda t: t.conv1d(Tensor.ones((1, 1, 2), dtype=t.dtype)).sum(),
    ],
)
def test_linear_and_centered_sums_have_zero_curvature_and_zero_third_order(fn):
    x = Tensor.ones((1, 3))
    second = grad(lambda t: grad(fn)(t).sum())
    np.testing.assert_array_equal(second(x).numpy(), np.zeros(x.shape))
    third = grad(lambda t: second(t).sum())(x)
    np.testing.assert_array_equal(third.numpy(), np.zeros(x.shape))
    assert grad(fn)(x).shape == x.shape


@pytest.mark.parametrize(
    "op",
    [
        "conv1d",
        "conv2d",
        "conv_transpose1d",
        "conv_transpose2d",
        "avg_pool2d",
        "max_pool2d",
        "adaptive_avg_pool2d",
        "adaptive_max_pool2d",
        "fft",
        "fft_complex",
        "ifft",
        "rfft",
        "irfft",
        "stft",
    ],
)
def test_new_first_order_capabilities(op):
    x = Tensor.ones(())
    for dtype in ("float32", "float64"):
        assert x.supports_backward(op, dtype)
    for dtype in ("float16", "bfloat16", "int32"):
        assert not x.supports_backward(op, dtype)


def test_unrelated_layers_require_explicit_detach():
    escaped = []
    x = Tensor(2.0)

    def save(t):
        escaped.append(t)
        return t.square()

    grad(save)(x)
    for f in (lambda t: escaped[0], lambda t: t * escaped[0]):
        with pytest.raises(AutogradError) as exc:
            grad(f)(x)
        assert exc.value.kind == "HigherOrderUnsupported"
    assert grad(lambda t: t * escaped[0].detach())(x).item() == 2.0


def test_vjp_seed_cannot_escape_an_unrelated_transform():
    x = Tensor(2.0)
    escaped = []

    def save(t):
        escaped.append(t)
        return t.square()

    grad(save)(x)

    def apply(t, seed):
        return vjp(lambda z: z.square(), t)[1](seed)

    for f in (lambda t: apply(t, escaped[0]), grad(lambda t: apply(t, escaped[0]))):
        with pytest.raises(AutogradError) as exc:
            f(x)
        assert exc.value.kind == "HigherOrderUnsupported"
    assert grad(lambda t: apply(t, escaped[0].detach()))(x).item() == 4.0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nonzero_high_orders_and_differentiable_zeros(dtype):
    x = Tensor(2.0, dtype=dtype)
    power, exponential, sine = (lambda t: t**4), Tensor.exp, Tensor.sin
    for n in range(1, 11):
        power, exponential, sine = grad(power), grad(exponential), grad(sine)
        assert power(x).item() == [32, 48, 48, 24, 0, 0, 0, 0, 0, 0][n - 1]
        tol = 1e-6 if dtype == "float32" else 1e-12
        assert exponential(x).item() == pytest.approx(np.exp(2), rel=tol)
        assert sine(x).item() == pytest.approx(np.sin(2 + n * np.pi / 2), rel=tol)


def test_skipped_ancestors_and_hvp_directions():
    from rivet.autograd import hvp

    x = Tensor(2.0, dtype="float64")
    mixed = grad(lambda a: grad(lambda b: grad(lambda c: c * a * b)(a))(a))
    assert mixed(x).item() == 1
    assert grad(lambda t: hvp(lambda z: z**3, t, t))(x).item() == 24


def test_cross_thread_trace_expires_after_forward():
    x = Tensor(2.0)
    escaped = []
    with ThreadPoolExecutor(max_workers=1) as pool:

        def cube(t):
            escaped.append(t)
            return pool.submit(lambda: t * t * t).result()

        assert grad(grad(grad(cube)))(x).item() == 6
        with pytest.raises(AutogradError) as error:
            pool.submit(escaped[0].square).result()
        assert error.value.kind == "HigherOrderUnsupported"
        assert grad(cube)(x).item() == 12


def test_parallel_checkpoint_and_nested_exception_recovery():
    from rivet.autograd import checkpoint, hessian, parallel_backward

    x = Tensor(2.0, dtype="float64").require_grad()
    x.backward()

    def fail(t):
        raise LookupError("nested callback")

    def energy(t):
        return checkpoint(lambda z: z**4, t) + t.exp()

    fourth = grad(grad(hessian(energy)))
    with parallel_backward(3):
        with pytest.raises(LookupError, match="nested callback"):
            grad(grad(grad(fail)))(x)
        for _ in range(3):
            assert fourth(x).item() == pytest.approx(24 + np.exp(2), rel=1e-12)
    assert x.grad.item() == 1
