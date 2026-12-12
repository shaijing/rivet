"""Nested transforms preserve outer dependencies and reject unsupported orders."""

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
    with pytest.raises(AutogradError) as exc:
        grad(d2)(x)
    assert exc.value.kind == "HigherOrderUnsupported"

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
def test_linear_and_centered_sums_have_zero_curvature_and_reject_third_order(fn):
    x = Tensor.ones((1, 3))
    second = grad(lambda t: grad(fn)(t).sum())
    np.testing.assert_array_equal(second(x).numpy(), np.zeros(x.shape))
    with pytest.raises(AutogradError) as exc:
        grad(lambda t: second(t).sum())(x)
    assert exc.value.kind == "HigherOrderUnsupported"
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
