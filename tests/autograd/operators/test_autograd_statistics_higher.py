"""Analytic nested derivatives of grouped reductions and prefix scans."""

import pytest

from rivet import Tensor
from rivet.autograd import grad, jvp, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_four_zero_factors_and_prefixes(dtype):
    zero = Tensor(0.0, dtype=dtype)

    def f(t):
        x = t.broadcast_to((2, 4)).t()
        return x.prod(0, keepdim=True).sum() + x.cumprod(0).sum()

    # 2 (t + t² + t³ + 2 t⁴)
    third = grad(grad(grad(f)))
    assert third(zero).item() == 12
    assert grad(third)(zero).item() == 96
    assert jvp(third, zero, Tensor(1.0, dtype=dtype))[1].item() == 96


def test_variance_seed_and_constant_standard_deviation():
    t = Tensor(2.0, dtype="float32")
    a = Tensor([1.0, -1.0, 0.0], dtype="float32")

    def f(z):
        return (a * z).var().square()

    def constant(z):
        return z.broadcast_to((4,)).std()

    assert grad(grad(grad(grad(f))))(t).item() == 24
    assert grad(grad(grad(constant)))(t).item() == 0


@pytest.mark.parametrize("offset", [0.0, 1e15])
def test_standard_deviation_grouping(offset):
    t = Tensor(1.0, dtype="float64")

    def f(z):
        one = Tensor(1.0, dtype="float64")
        x = Tensor.stack([z, -z, one, -one]).reshape((2, 2))
        return (x + offset).t().std((0, 1), correction=2)

    # sqrt(1+t²)
    third = grad(grad(grad(f)))
    assert third(t).item() == pytest.approx(-3 / 2**2.5, abs=1e-12)
    assert grad(third)(t).item() == pytest.approx(9 / 2**3.5, abs=1e-12)


@pytest.mark.parametrize("op", ["prod", "cumprod", "var", "std"])
def test_grad_through_pullback_seed(op):
    t = Tensor(2.0, dtype="float64")

    def from_seed(x):
        one = Tensor(1.0, dtype="float64")
        xs = Tensor.stack([x, -x, one, -one])

        def f(z):
            if op == "cumprod":
                return z.cumprod(0).sum()
            if op == "prod":
                return z.prod()
            return getattr(z, op)(correction=2)

        def project(g):
            return vjp(f, xs)[1](g)[0]

        return grad(project)(x)

    # For the seed derivative evaluate df/dz0 along z=(t,-t,1,-1).
    # The four expressions are t, 1-t, t, t/(2 sqrt(1+t²)).
    expected = {"prod": 1, "cumprod": -1, "var": 1, "std": 0.5 / 5**1.5}
    assert grad(from_seed)(t).item() == pytest.approx(expected[op], abs=1e-12)


@pytest.mark.parametrize(
    "modes", ["FFF", "FFR", "FRF", "FRR", "RFF", "RFR", "RRF", "RRR"]
)
def test_mixed_third_derivatives(modes):
    one = Tensor(1.0, dtype="float64")

    def directional(f):
        return lambda t: jvp(f, t, one)[1]

    def sigma(t):
        return Tensor.stack([t, -t, one, -one]).std(correction=2)

    def variance_squared(t):
        return Tensor.stack([t, -t, t * 0.0]).var().square()

    for f, expected in [
        (lambda t: t.broadcast_to((4,)).prod(), 24.0),
        (lambda t: t.broadcast_to((4,)).cumprod(0).sum(), 30.0),
        (variance_squared, 24.0),
        (sigma, -3 / 2**2.5),
    ]:
        for mode in modes:
            f = grad(f) if mode == "R" else directional(f)
        assert f(one).item() == pytest.approx(expected, abs=1e-12)
