"""Extreme pullbacks use relative budgets and check the sign of small results."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, vjp


def assert_relative(actual, expected, dtype):
    expected = np.asarray(expected, dtype=dtype)
    assert np.all(expected != 0)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
    np.testing.assert_allclose(
        actual, expected, rtol=3e-7 if dtype == "float32" else 3e-15, atol=0
    )


@pytest.mark.parametrize(("dtype", "magnitude"), [("float32", 30), ("float64", 300)])
@pytest.mark.parametrize("op", [Tensor.recip, Tensor.rsqrt, Tensor.log])
def test_rescale_before_rounding(dtype, magnitude, op):
    x = Tensor([10.0**magnitude, 10.0**-magnitude], dtype=dtype)
    seed = x
    with localcontext() as ctx:
        ctx.prec = 80
        values = [Decimal.from_float(float(t)) for t in x.numpy()]
        if op is Tensor.recip:
            expected = [-1 / t for t in values]
        elif op is Tensor.rsqrt:
            expected = [Decimal("-0.5") / t.sqrt() for t in values]
        else:
            expected = [1, 1]
    assert_relative(vjp(op, x)[1](seed).numpy(), expected, dtype)


@pytest.mark.parametrize(
    ("dtype", "limit", "scale"), [("float32", 120, 1e20), ("float64", 1000, 1e300)]
)
def test_exp_seed_and_saturated_softmax(dtype, limit, scale):
    x = Tensor([-float(limit), float(limit)], dtype=dtype)
    g = Tensor([scale, 1 / scale], dtype=dtype)
    with localcontext() as ctx:
        ctx.prec = 80
        expected = [
            Decimal.from_float(float(seed)) * Decimal(t).exp()
            for seed, t in zip(g.numpy(), [-limit, limit], strict=True)
        ]
    for op in (Tensor.exp, Tensor.expm1):
        assert_relative(vjp(op, x)[1](g).numpy(), expected, dtype)

    x = Tensor([0.0, -float(limit)], dtype=dtype)
    g = Tensor([0.0, scale], dtype=dtype)
    # The omitted denominator (1 + exp(-limit))² rounds to 1 in both dtypes.
    assert_relative(
        vjp(Tensor.softmax, x)[1](g).numpy(), [-expected[0], expected[0]], dtype
    )

    # The extra (1 - 2p) in the second derivative also rounds to 1.
    direction = Tensor([0.0, 1.0], dtype=dtype)
    hvp = grad(lambda t: (vjp(Tensor.softmax, t)[1](g) * direction).sum())(x)
    assert_relative(hvp.numpy(), [-expected[0], expected[0]], dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_maximal_finite_seeds(dtype):
    maximum = float(np.finfo(dtype).max)
    x = Tensor([0.0, -2.0], dtype=dtype)
    g = Tensor([maximum, -maximum], dtype=dtype)
    with localcontext() as ctx:
        ctx.prec = 80
        r = Decimal(-2).exp()
        a = Decimal.from_float(maximum) * 2 * r / (1 + r) ** 2
    assert_relative(vjp(Tensor.softmax, x)[1](g).numpy(), [a, -a], dtype)

    constant = Tensor([maximum, maximum], dtype=dtype)
    np.testing.assert_array_equal(
        vjp(Tensor.softmax, x)[1](constant).numpy(), [0.0, 0.0]
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nonfinite_and_signed_zero(dtype):
    tiny = float(np.finfo(dtype).smallest_subnormal)
    x = Tensor([0.0, -0.0, np.inf, np.nan, tiny], dtype=dtype)
    seed = Tensor([1.0, 1.0, 1.0, 1.0, tiny], dtype=dtype)
    for fn, expected in (
        (Tensor.recip, [-np.inf, -np.inf, -0.0, np.nan, -np.inf]),
        (Tensor.rsqrt, [-np.inf, -np.inf, -0.0, np.nan, -0.5 / np.sqrt(tiny)]),
        (Tensor.log, [np.inf, -np.inf, 0.0, np.nan, 1.0]),
        (Tensor.exp, [1.0, 1.0, np.inf, np.nan, tiny]),
    ):
        actual = vjp(fn, x)[1](seed).numpy()
        np.testing.assert_array_equal(actual, np.asarray(expected, dtype=dtype))
        assert np.signbit(actual[2]) == np.signbit(expected[2])

    x = Tensor([[np.inf, np.inf], [-np.inf, -np.inf], [np.nan, 0.0]], dtype=dtype)
    seed = Tensor([[1.0, -1.0]] * 3, dtype=dtype)
    np.testing.assert_array_equal(
        vjp(Tensor.softmax, x)[1](seed).numpy(),
        [[0.5, -0.5], [0.5, -0.5], [np.nan, np.nan]],
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_norm_and_feature_statistics(dtype):
    maximum = float(np.finfo(dtype).max)
    tiny = float(np.finfo(dtype).smallest_subnormal)
    for v in [maximum, tiny, np.inf, np.nan, -0.0]:
        np.testing.assert_equal(Tensor([v, 0.0], dtype=dtype).norm().item(), abs(v))

    # Choose a seed orthogonal to both the mean and normalized feature vector.
    x = Tensor([maximum, -maximum, maximum, -maximum], dtype=dtype)
    seed = Tensor([1.0, 1.0, -1.0, -1.0], dtype=dtype)
    _, pb = vjp(lambda t: t.layer_norm(4, eps=1.0), x)
    assert_relative(pb(seed).numpy(), seed.numpy().astype("float64") / maximum, dtype)


def test_nested_exp_preserves_two_small_cotangents():
    x = Tensor(690.0, dtype="float64")
    g = Tensor(1e-300, dtype="float64")
    with localcontext() as ctx:
        ctx.prec = 80
        expected = Decimal(690).exp() * Decimal.from_float(g.item()) ** 2
    dx = grad(lambda t: vjp(Tensor.exp, t)[1](g) * g)(x)
    assert_relative(dx.item(), expected, x.dtype)
