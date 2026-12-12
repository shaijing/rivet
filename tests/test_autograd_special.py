"""Special function chains share the same eager and staged derivative rules."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    Primitive,
    TensorSpec,
    grad,
    jvp,
    linearize,
    make_ir,
    vjp,
    vmap,
)

OPS = ("erf", "erfc", "erfinv", "gamma", "lgamma", "digamma", "polygamma", "log_ndtr")


def operation(name):
    if name == "polygamma":
        return lambda t: t.polygamma(2)
    return lambda t: getattr(t, name)()


@pytest.mark.parametrize("name", OPS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_strided_primal_and_slope(name, dtype):
    sp = pytest.importorskip("scipy.special")
    data = np.array([[0.1, 0.375, 0.8125], [0.25, 0.5, 0.9375]], dtype=dtype)
    x = Tensor.from_numpy(data).t()
    a = data.T.astype(float)
    reference = (
        sp.polygamma(2, a)
        if name == "polygamma"
        else getattr(sp, "gammaln" if name == "lgamma" else name)(a)
    )
    slopes = {
        "erf": 2 * np.exp(-a * a) / np.sqrt(np.pi),
        "erfc": -2 * np.exp(-a * a) / np.sqrt(np.pi),
        "erfinv": np.sqrt(np.pi) / 2 * np.exp(sp.erfinv(a) ** 2),
        "gamma": sp.gamma(a) * sp.digamma(a),
        "lgamma": sp.digamma(a),
        "digamma": sp.polygamma(1, a),
        "polygamma": sp.polygamma(3, a),
        "log_ndtr": np.exp(-0.5 * a * a - sp.log_ndtr(a)) / np.sqrt(2 * np.pi),
    }

    def check(actual, expected):
        assert actual.dtype == dtype and actual.shape == a.shape
        np.testing.assert_allclose(
            actual.numpy(), expected, rtol=3e-6 if dtype == "float32" else 3e-13
        )

    fn = operation(name)
    p = make_ir(fn, x)
    op = Primitive(name, order=2) if name == "polygamma" else Primitive(name)
    assert op.infer(TensorSpec.of(x)) == TensorSpec.of(x)
    assert op.order == (2 if name == "polygamma" else None)
    check(op.execute(x), reference)
    check(vmap(make_ir(fn, x[0]))(x), reference)
    y, push = linearize(fn, x)
    mapped, staged = p.linearize()(x)
    check(y, reference)
    check(mapped, reference)
    d = x * 2
    w = -x
    for handle in (staged, push.verified()):
        check(handle(d), 2 * a * slopes[name])
        check(handle.transpose()(w)[0], -a * slopes[name])
    check(jvp(fn, x, d)[1], 2 * a * slopes[name])
    check(vjp(fn, x)[1](w), -a * slopes[name])
    if name in {"erf", "erfc", "gamma", "lgamma"}:
        check(p.compile()(x), reference)
    else:
        with pytest.raises(ValueError, match=name):
            p.compile()


@pytest.mark.parametrize("name", OPS)
def test_third_derivatives_jax_x64(name):
    jax = pytest.importorskip("jax")
    sp = pytest.importorskip("jax.scipy.special")
    if name == "polygamma":

        def reference(t):
            return sp.polygamma(2, t)
    else:
        reference = getattr(sp, "gammaln" if name == "lgamma" else name)
    f = operation(name)
    x = Tensor(0.625)
    p = make_ir(f, x)
    with jax.enable_x64():
        for _ in range(3):
            f, reference, p = grad(f), jax.grad(reference), p.grad().optimized()
            expected = float(reference(0.625))
            for value in (f(x), p(x)[0]):
                assert value.item() == pytest.approx(expected, rel=1e-10, abs=2e-12)


def test_negative_reflection_poles_high_orders_and_tails():
    sp = pytest.importorskip("scipy.special")
    data = np.array([-12.5, -2.3, -1.75, -0.5, 0.25, 2.0, 120.0])
    x = Tensor.from_numpy(data)
    for name in ("gamma", "lgamma", "digamma"):
        ref = getattr(sp, "gammaln" if name == "lgamma" else name)(data)
        np.testing.assert_allclose(
            operation(name)(x).numpy(), ref, rtol=2e-12, atol=3e-14
        )
    for n in [0, 1, 2, 3, 8, 11]:
        reference = sp.polygamma(n, data)
        if n == 8:
            # The negative half-integer series cancels pairwise. A direct
            # double-precision sum loses four digits at -12.5. This value
            # was cross-checked at 60 decimal digits with mpmath.
            reference[0] = -6.070864835734959e-6
        np.testing.assert_allclose(
            x.polygamma(n).numpy(), reference, rtol=2e-12, atol=3e-12
        )
    with pytest.raises(OverflowError):
        x.polygamma(-1)
    with pytest.raises(ValueError, match="order"):
        Primitive("polygamma")
    edge = Tensor([-1.1, -1.0, -0.0, 0.0, 1.0, 1.1]).erfinv().numpy()
    assert np.isnan(edge[[0, 5]]).all() and np.signbit(edge[2])
    assert np.isneginf(edge[1]) and np.isposinf(edge[4])
    assert np.isnan(Tensor(-2.0).digamma().item())
    tail = np.array([-1000.0, -40.0, -11.0, 0.0, 8.0, 15.0])
    np.testing.assert_allclose(
        Tensor.from_numpy(tail).log_ndtr().numpy(), sp.log_ndtr(tail), rtol=1e-13
    )
    assert grad(Tensor.log_ndtr)(Tensor(-1e30)).item() == pytest.approx(1e30)
    assert grad(grad(Tensor.log_ndtr))(Tensor(-1e30)).item() == pytest.approx(-1.0)


def test_ninth_order_erf_from_maclaurin_series():
    x = Tensor(0.0)
    f = Tensor.erf
    p = make_ir(lambda t: t.erf(), x)
    for _ in range(9):
        f = grad(f)
        p = p.grad().optimized()
    expected = 2 / np.sqrt(np.pi) * 1680
    assert f(x).item() == pytest.approx(expected, rel=1e-13)
    assert p(x)[0].item() == pytest.approx(expected, rel=1e-13)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_beta_broadcast_both_arguments_and_mixed_derivative(dtype):
    sp = pytest.importorskip("scipy.special")
    a = np.array([[0.5], [2.0]], dtype=dtype)
    b = np.array([0.75, 2.0, 3.0], dtype=dtype)
    x, y = Tensor.from_numpy(a), Tensor.from_numpy(b)
    p = make_ir(lambda u, v: u.beta(v), x, y)
    ref = sp.beta(a.astype(float), b.astype(float))
    tol = 3e-6 if dtype == "float32" else 1e-12
    for actual in (x.beta(y), p(x, y), p.compile()(x, y)):
        np.testing.assert_allclose(actual.numpy(), ref, rtol=tol)
    da = ref * (sp.digamma(a.astype(float)) - sp.digamma((a + b).astype(float)))
    db = ref * (sp.digamma(b.astype(float)) - sp.digamma((a + b).astype(float)))
    for handle in (
        linearize(lambda u, v: u.beta(v), x, y)[1].verified(),
        p.linearize()(x, y)[1],
    ):
        np.testing.assert_allclose(handle(x, y).numpy(), a * da + b * db, rtol=tol)
        ga, gb = handle.transpose()(Tensor.ones(ref.shape, dtype=dtype))
        np.testing.assert_allclose(ga.numpy(), da.sum(1, keepdims=True), rtol=tol)
        np.testing.assert_allclose(gb.numpy(), db.sum(0), rtol=tol)
    t = Tensor(1.0)
    cross = grad(grad(lambda a, b: a.beta(b), 0), 1)(t, t)
    assert cross.item() == pytest.approx(2.0 - np.pi**2 / 6)
    assert np.isnan(Tensor(-0.25).beta(t).item())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_static_parameter_chains_and_domains(dtype):
    sp = pytest.importorskip("scipy.special")
    x = Tensor([[0.25, 0.5, 0.75], [0.125, 0.625, 0.875]], dtype=dtype).t()
    q = x.numpy().astype(float)
    a, b = 2.5, 3.75
    s = 2.125
    cases = [
        (
            "betainc",
            {"a": a, "b": b},
            sp.betainc(a, b, q),
            q ** (a - 1) * (1 - q) ** (b - 1) / sp.beta(a, b),
        ),
        ("zeta", {"s": s}, sp.zeta(s, q), -s * sp.zeta(s + 1, q)),
        ("bessel_jn", {"order": 2}, sp.jv(2, q), sp.jvp(2, q)),
        ("bessel_yn", {"order": 2}, sp.yv(2, q), sp.yvp(2, q)),
    ]
    tol = 5e-6 if dtype == "float32" else 3e-12
    for name, kw, expected, derivative in cases:

        def f(t, name=name, kw=kw):
            return getattr(t, name)(**kw)

        op = Primitive(name, **kw)
        p = make_ir(f, x)
        for actual in (f(x), op.execute(x), p(x), vmap(make_ir(f, x[0]))(x)):
            np.testing.assert_allclose(actual.numpy(), expected, rtol=tol)
        for linear in (linearize(f, x)[1].verified(), p.linearize()(x)[1]):
            np.testing.assert_allclose(linear(x).numpy(), q * derivative, rtol=tol)
            np.testing.assert_allclose(
                linear.transpose()(x)[0].numpy(), q * derivative, rtol=tol
            )
        if name.startswith("bessel"):
            np.testing.assert_allclose(p.compile()(x).numpy(), expected, rtol=tol)
        else:
            with pytest.raises(ValueError, match=name):
                p.compile()
    assert Primitive("betainc", a=a, b=b).beta_shape == (a, b)
    assert Primitive("zeta", s=s).zeta_exponent == s
    assert Primitive("bessel_jn", order=2).order == 2
    for fn in [
        lambda: x.betainc(0.0, 1.0),
        lambda: x.zeta(1.0),
        lambda: x.betainc(1.0, float("inf")),
    ]:
        with pytest.raises(ValueError):
            fn()
    for fn in [lambda: x.betainc(x, 1.0), lambda: x.zeta(x), lambda: x.bessel_jn(x)]:
        with pytest.raises(TypeError):
            fn()


def test_beta_zeta_and_bessel_third_derivatives():
    sp = pytest.importorskip("scipy.special")
    x = Tensor(0.25)
    for op, expected in [
        (lambda t: t.betainc(2.0, 3.0), -30.0),
        (lambda t: t.zeta(2.0), -24.0 * sp.zeta(5.0, 0.25)),
        (lambda t: t.bessel_jn(3), sp.jvp(3, 0.25, 3)),
        (lambda t: t.bessel_yn(3), sp.yvp(3, 0.25, 3)),
    ]:
        p = make_ir(op, x)
        for _ in range(3):
            op, p = grad(op), p.grad().optimized()
        for result in (op(x), p(x)[0]):
            assert result.item() == pytest.approx(expected, rel=1e-11)

    # Distinct static orders and exponents participate in the CSE key.
    p = make_ir(
        lambda t: (t.bessel_jn(1), t.bessel_jn(2), t.zeta(2.0), t.zeta(3.0)), x
    ).optimized()
    assert p.instruction_count == 4
    assert grad(lambda t: t.bessel_jn(1))(Tensor(0.0)).item() == 0.5
    assert np.isneginf(Tensor(0.0).bessel_yn(1).item())
    assert np.isnan(Tensor(-1.0).bessel_yn(0).item())
    assert np.isnan(Tensor(-2.0).zeta(2.0).item())
    assert np.isnan(Tensor(1.1).betainc(1.0, 1.0).item())


@pytest.mark.parametrize("endpoint,d2,d3", [(0.0, 12.0, -48.0), (1.0, 0.0, 24.0)])
def test_incomplete_beta_polynomial_endpoints(endpoint, d2, d3):
    # I_x(2,3) = 6x² - 8x³ + 3x⁴, including both endpoints.
    x = Tensor(endpoint)

    def f(t):
        return t.betainc(2.0, 3.0)

    p = make_ir(f, x)
    for target in (0.0, d2, d3):
        f, p = grad(f), p.grad().optimized()
        for value in (f(x), p(x)[0]):
            assert value.item() == pytest.approx(target, abs=1e-12)
