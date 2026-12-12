"""A Taylor transform with analytic, repeated-JVP and independent JAX oracles."""

import math

import numpy as np
import pytest

from rivet import RandomKey, Tensor
from rivet.autograd import checkpoint, cond, grad, jet, jet2, jit, jvp, make_ir


def scalar(n):
    return Tensor(n, dtype="float64")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cube_scaling_truncation_and_reuse(dtype):
    calls = []

    def cube(z):
        calls.append(1)
        return z**3

    def t(n):
        return Tensor(n, dtype=dtype)

    x = t(2)
    primals = (x,)
    scaled = ((t(1), t(2), t(0), t(0)),)
    ordinary = ((t(1), t(1), t(0), t(0)),)
    expected = [12, 36, 78, 216]
    y, c = jet(cube, list(primals), [list(scaled[0])])
    assert y.item() == 8 and [v.item() for v in c] == expected
    assert len(calls) == 1
    _, unscaled = jet2(cube, primals, ordinary)
    np.testing.assert_allclose([v.item() for v in unscaled], [12, 18, 13, 9], rtol=2e-6)
    p = make_ir(cube, x)
    assert len(calls) == 3
    q = p.jet(4)
    q.validate()
    for f in (q, q.optimized(), q.compile()):
        result, coeff = f(primals, scaled)
        assert result.item() == 8 and [v.item() for v in coeff] == expected
    assert len(calls) == 3
    y, terms = p.jet(0)(primals, ((),))
    assert y.item() == 8 and terms == ()
    _, series = jet(p, primals, ((t(1), t(2)),))
    assert [v.item() for v in series] == expected[:2]


@pytest.mark.parametrize("factorial_scaled", [True, False])
@pytest.mark.parametrize("order", [1, 3, 6])
def test_two_input_curves_against_jax(factorial_scaled, order):
    jax = pytest.importorskip("jax")
    jax_jet = pytest.importorskip("jax.experimental.jet").jet
    jnp = jax.numpy
    rng = np.random.default_rng(619)
    primals = [rng.uniform(0.5, 1.5, size=(2, 3)), rng.uniform(0.1, 0.7, size=(3,))]
    series = [[rng.normal(size=x.shape) / 5 for _ in range(order)] for x in primals]

    def f(a, b):
        return ((a + b).sin() * b.exp() / (2 + b)).sum(), a**3 + b.log()

    def ref(a, b):
        return (jnp.sin(a + b) * jnp.exp(b) / (2 + b)).sum(), a**3 + jnp.log(b)

    with jax.enable_x64():
        actual, terms = jet(
            f,
            list(map(Tensor.from_numpy, primals)),
            [list(map(Tensor.from_numpy, x)) for x in series],
            factorial_scaled=factorial_scaled,
        )
        expected, reference = jax_jet(
            ref,
            tuple(map(jnp.asarray, primals)),
            tuple(tuple(map(jnp.asarray, x)) for x in series),
            factorial_scaled=factorial_scaled,
        )
        for u, v in zip(
            (*actual, *terms[0], *terms[1]),
            (*expected, *reference[0], *reference[1]),
            strict=True,
        ):
            np.testing.assert_allclose(u.numpy(), np.asarray(v), rtol=2e-10, atol=3e-12)


def test_nonzero_high_order_against_nested_jvp_and_analytic_coefficients():
    x = scalar(0.6)
    one = scalar(1.0)

    def f(t):
        return t.sin() * t.exp()

    _, terms = jet(f, (x,), ((one,) + (scalar(0.0),) * 11,))
    nested = f
    for k, t in enumerate(terms, 1):
        expected = 2 ** (k / 2) * math.exp(0.6) * math.sin(0.6 + k * math.pi / 4)
        assert t.item() == pytest.approx(expected, rel=1e-11)
        if k <= 5:
            nested = lambda z, g=nested: jvp(g, z, one)[1]
            assert t.item() == pytest.approx(nested(x).item(), rel=2e-12)


def test_zero_origin_aliases_and_derivatives_of_terms():
    x = scalar(2.0)
    one = scalar(1.0)
    zero = scalar(0.0)
    _, terms = jet(lambda a, b: a * b, (x, x), ((one, zero), (x, zero)))
    assert [t.item() for t in terms] == [6.0, 4.0]
    _, terms = jet(lambda t: t**3, (zero,), ((one, zero, zero, zero),))
    assert [t.item() for t in terms] == [0, 0, 6, 0]

    def third(t):
        return jet(lambda a: a**4, (t,), ((one, zero, zero),))[1][2]

    assert grad(third)(x).item() == 24.0
    assert jit(third)(x).item() == 48.0


def test_matrix_tree_shapes_branch_random_and_custom_rules():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    d = x.ones_like()
    q = make_ir(
        lambda a: {"y": [a["w"] @ a["w"].T, a["w"].stop_gradient()]},
        {"w": x, "name": "held"},
    ).jet(2)
    _, terms = q(
        ({"w": x, "name": "held"},), ({"w": (d, x.zeros_like()), "name": None},)
    )
    first, second = terms["y"][0]
    np.testing.assert_array_equal(first.numpy(), [[6.0, 10.0], [10.0, 14.0]])
    np.testing.assert_array_equal(second.numpy(), np.full((2, 2), 4.0))
    assert all(not np.any(y.numpy()) for y in terms["y"][1])

    def model(t):
        return cond(t, lambda z: z.square(), lambda z: -z, t) + t.random_normal(
            RandomKey(3)
        )

    a = scalar(2.0)
    _, terms = jet(model, (a,), ((scalar(1.0), scalar(0.0)),))
    assert [v.item() for v in terms] == [4, 2]

    p = make_ir(lambda t: t.square(), a)
    rule = make_ir(lambda t, d: 3 * t * d, a, a)
    for op in [p.custom_jvp(rule), p.custom_vjp(rule, supports_higher_order=True)]:
        y, terms = jet(op, (a,), ((scalar(1.0), scalar(0.0)),))
        assert y.item() == 4 and [v.item() for v in terms] == [6, 3]
    with pytest.raises(RuntimeError, match="higher"):
        p.custom_vjp(rule).jet(1)
    _, series = jet(lambda x: checkpoint(lambda u: u.square(), x), (a,), ((a, a),))
    assert [t.item() for t in series] == [8.0, 16.0]


def test_series_validation_rejects_mismatches_before_applying_the_program():
    a = scalar(1.0)
    with pytest.raises(ValueError, match="one series"):
        jet(lambda x: x, (a,), ())
    with pytest.raises(ValueError, match="order"):
        jet(lambda x, y: x + y, (a, a), ((a,), ()))
    with pytest.raises(ValueError):
        jet(lambda x: x, (a,), ((Tensor([1.0]),),))
    with pytest.raises(ValueError):
        jet(lambda x: x, (a,), ((Tensor(1.0, dtype="float32"),),))
