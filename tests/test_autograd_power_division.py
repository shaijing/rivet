"""Weighted VJPs must round after scaling, even if a local slope overflows."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, vjp


def check(actual, exact):
    expected = np.asarray(float(exact), dtype=actual.dtype)
    assert expected != 0 and np.isfinite(expected)
    value = actual.item()
    assert np.signbit(value) == np.signbit(expected)
    np.testing.assert_allclose(
        value, expected, atol=0, rtol=8 * np.finfo(actual.dtype).eps
    )


@pytest.mark.parametrize(
    "dtype,x,n,g",
    [
        ("float32", 0.5, 4, 1e38),
        ("float32", 1e-25, 3, 1e30),
        ("float32", -1e-25, 4, -1e38),
        ("float32", 1e20, 3, 1e-20),
        ("float64", 1e-200, 3, 1e300),
        ("float64", 1e200, 3, 1e-300),
        ("float64", -1e200, 4, -1e-300),
        ("float64", 2.0, 1024, np.nextafter(0.0, 1.0)),
        ("float64", 0.5, 1025, np.finfo(float).max),
    ],
)
def test_weighted_power(dtype, x, n, g):
    x, g, exponent = (Tensor(float(t), dtype=dtype) for t in (x, g, n))
    with localcontext() as ctx:
        ctx.prec = 90
        base, seed = Decimal(x.item()), Decimal(g.item())
        exact = seed * n * base ** (n - 1)
        for power in (
            lambda t: t**n,
            lambda t: t ** float(n),
            lambda t: t**exponent,
            lambda t: t.powi(n),
            lambda t: t.powi_scalar(n),
        ):
            check(vjp(power, x)[1](g), exact)
        if base > 0:
            dn = seed * base**n * base.ln()
            if (
                0 < abs(dn) <= Decimal(float(np.finfo(dtype).max))
                and np.asarray(float(dn), dtype=dtype) != 0
            ):
                check(vjp(lambda t: x**t, exponent)[1](g), dn)


@pytest.mark.parametrize(
    "dtype,x,y,g",
    [
        ("float32", 1e-20, 1e20, 1e30),
        ("float32", 1e20, -1e-20, 1e-30),
        ("float32", 1e30, 1e30, -1e30),
        ("float64", 1e-200, 1e200, 1e300),
        ("float64", 1e200, -1e-200, 1e-300),
        ("float64", 1e300, 1e300, 1e300),
        ("float64", 1e-300, -1e-300, 1e-300),
        ("float64", 1.0, 2.0, -4 * np.nextafter(0.0, 1.0)),
    ],
)
def test_weighted_division(dtype, x, y, g):
    x, y, g = (Tensor(float(t), dtype=dtype) for t in (x, y, g))
    with localcontext() as ctx:
        ctx.prec = 90
        a, b, seed = map(Decimal, (x.item(), y.item(), g.item()))
        for quotient in (lambda t: x / t, lambda t: x.item() / t):
            check(vjp(quotient, y)[1](g), -seed * a / (b * b))
        for quotient in (lambda t: t / y, lambda t: t / y.item()):
            check(vjp(quotient, x)[1](g), seed / b)


def test_weighted_second_derivatives():
    x = Tensor(1e-200, dtype="float64")
    g = Tensor(1e300, dtype="float64")
    n = Tensor(4.0, dtype="float64")
    for power in (
        lambda t: t**4,
        lambda t: t**4.0,
        lambda t: t**n,
        lambda t: t.powi(4),
    ):
        check(grad(grad(lambda t, power=power: power(t) * g))(x), 12e-100)
    y = Tensor(1e200, dtype="float64")
    check(grad(grad(lambda t: g / t * g))(y), 2)
    check(grad(grad(lambda a, b: a / b * g, 1), 0)(x, y), -1e-100)


@pytest.mark.parametrize("op", ["pow", "div"])
@pytest.mark.parametrize("reference", ["differences", "torch", "jax"])
def test_weighted_hessian(op, reference):
    def f(x, y, g):
        return (x**y if op == "pow" else x / y) * g

    values = (1.7, 2.3, -0.8)
    args = tuple(Tensor(v, dtype="float64") for v in values)
    if reference == "torch":
        torch = pytest.importorskip("torch")
        torch_args = tuple(torch.tensor(v, dtype=torch.float64) for v in values)
        hessian = torch.autograd.functional.hessian(f, torch_args)
    elif reference == "jax":
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            hessian = jax.hessian(f, argnums=(0, 1, 2))(*map(jnp.asarray, values))
    for i in range(3):
        first = grad(f, i)
        for j in range(3):
            actual = grad(first, j)(*args).item()
            if reference == "differences":
                high, low = list(args), list(args)
                high[j], low[j] = args[j] + 1e-5, args[j] - 1e-5
                diff = (first(*high).item() - first(*low).item()) / 2e-5
                np.testing.assert_allclose(actual, diff, atol=1e-10, rtol=1e-9)
            else:
                np.testing.assert_allclose(actual, hessian[i][j].item(), rtol=1e-12)


@pytest.mark.parametrize("base,n", [(1e300, 0.1), (1e-300, 0.1), (1e300, -0.01)])
def test_fractional_power_preserves_the_exponent(base, n):
    x = Tensor(base, dtype="float64")
    y = Tensor(n, dtype="float64")
    with localcontext() as ctx:
        ctx.prec = 90
        expected = Decimal(n) * Decimal(base) ** (Decimal(n) - 1)
        check(grad(lambda t: t**n)(x), expected)
        check(grad(lambda t: t**y)(x), expected)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nonfinite_weights_and_signed_zero(dtype):
    x = Tensor([0.0, -0.0, np.inf, -np.inf, np.nan], dtype=dtype)
    y = Tensor(2.0, dtype=dtype)
    for power in (lambda t: t**2.0, lambda t: t**y, lambda t: t.powi(2)):
        dx = grad(lambda t, power=power: power(t).sum())(x).numpy()
        np.testing.assert_array_equal(dx, [0.0, -0.0, np.inf, -np.inf, np.nan])
        np.testing.assert_array_equal(np.signbit(dx[:2]), [False, True])
    dy = grad(lambda t: (1.0 / t).sum())(x).numpy()
    np.testing.assert_array_equal(dy, [-np.inf, -np.inf, -0.0, -0.0, np.nan])
    assert np.signbit(dy[:4]).all()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_broadcast_power_and_transposed_seed(dtype):
    x = Tensor([[0.5], [0.25]], dtype=dtype).require_grad()
    y = Tensor([4.0, 5.0], dtype=dtype).require_grad()
    g = Tensor([[1e38, 1e38], [-1e38, 1e38]], dtype=dtype).t()
    out = x**y
    out.backward(g)
    a, b, seed = [t.detach().numpy().astype("float64") for t in (x, y, g)]
    expected_x = (b * seed * a ** (b - 1)).sum(axis=1, keepdims=True)
    expected_y = (seed * a**b * np.log(a)).sum(axis=0)
    np.testing.assert_allclose(x.grad.numpy(), expected_x, rtol=8 * np.finfo(dtype).eps)
    np.testing.assert_allclose(y.grad.numpy(), expected_y, rtol=8 * np.finfo(dtype).eps)
    repeated = grad(lambda t: (t**t).sum())(x.detach())
    np.testing.assert_allclose(
        repeated.numpy(), a**a * (1 + np.log(a)), rtol=8 * np.finfo(dtype).eps
    )


def test_dense_mixed_exponents_match_strided_vjp():
    x = Tensor([1e-25, 0.5, 1e20, 2.0, 0.0, -2.0, 1e-20, 3.0], dtype="float32")
    n = Tensor([3.0, 4.0, 3.0, 0.0, 0.0, -3.0, 2.0, 4.0], dtype="float32")
    g = Tensor([1e30, 1e38, 1e-20, 3.0, 1.0, 2.0, -1e-20, -1.0], dtype="float32")
    dense = vjp(lambda t: t**n, x)[1](g)
    strided = Tensor.stack([n, n], 1).t()[0]
    assert not strided.is_contiguous()
    other = vjp(lambda t: t**strided, x)[1](g)
    np.testing.assert_array_equal(dense.numpy(), other.numpy())
    with localcontext() as ctx:
        ctx.prec = 90
        expected = []
        for base, power, seed in zip(x.numpy(), n.numpy(), g.numpy(), strict=True):
            term = Decimal(float(seed)) * int(power)
            expected.append(
                float(term * Decimal(float(base)) ** (int(power) - 1)) if power else 0
            )
        np.testing.assert_array_equal(
            dense.numpy(), np.asarray(expected, dtype="float32")
        )


@pytest.mark.parametrize("base", [1e-300, 1e300, -0.0, -np.inf])
def test_large_even_exponent_with_extreme_base(base):
    x = Tensor(base, dtype="float64")
    n = Tensor(1e20, dtype="float64")
    for op in (lambda t: t.powf(1e20), lambda t: t.pow(n)):
        df = grad(op)
        first = df(x).item()
        second = grad(df)(x).item()
        magnitude = 0.0 if abs(base) < 1 else np.inf
        assert first == np.copysign(magnitude, base)
        assert np.signbit(first) == np.signbit(base)
        assert second == magnitude and not np.signbit(second)
