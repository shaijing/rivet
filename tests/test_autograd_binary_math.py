"""Polar coordinates use one slope construction across eager, SSA and native AD."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    Primitive,
    PrimitiveRegistry,
    TensorSpec,
    grad,
    linearize,
    make_ir,
    vjp,
)


@pytest.mark.parametrize("name", ["atan2", "hypot"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_broadcast_strides_and_cached_polar_partials(name, dtype):
    a = np.array([[3, -2], [1, 4], [-5, 6]], dtype=dtype).T
    b = np.array([-4, 2, 7], dtype=dtype)
    x, y = Tensor.from_numpy(a.T.copy()).t(), Tensor.from_numpy(b.copy())
    dx = Tensor.from_numpy(np.array([[2, 3, -1], [4, -5, 6]], dtype=dtype))
    dy = Tensor.from_numpy(np.array([-2, 3, 5], dtype=dtype))
    seed = dx
    radius = np.hypot(a, b)
    if name == "hypot":
        value, da, db = radius, a / radius, b / radius
    else:
        value, da, db = np.arctan2(a, b), b / radius**2, -a / radius**2

    def f(t, s):
        return getattr(t, name)(s)

    def check(actual, expected):
        tol = 2e-6 if dtype == "float32" else 2e-14
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual.numpy(), expected, rtol=tol, atol=tol)

    p = make_ir(f, x, y)
    prim = Primitive(name)
    assert prim.arity == 2
    check(prim.execute(x, y), value)
    check(p.compile()(x, y), value)
    check(
        p.vmap(2, (0, None))(Tensor.from_numpy(np.stack([a, a])), y),
        np.stack([value, value]),
    )
    result, staged = p.linearize()(x, y)
    eager_result, eager = linearize(f, x, y)
    check(result, value)
    check(eager_result, value)
    tangent = da * dx.numpy() + db * dy.numpy()
    check(p.jvp()(x, y, dx, dy)[1], tangent)
    _, pull = vjp(f, x, y)
    for handle in (staged, eager.verified()):
        check(handle(dx, dy), tangent)
        check(handle.transpose().transpose()(dx, dy), tangent)
    for gx, gy in (
        pull(seed),
        staged.transpose()(seed),
        eager.verified().transpose()(seed),
        p.vjp()(x, y, seed),
        p.vjp().compile()(x, y, seed),
    ):
        check(gx, da * seed.numpy())
        check(gy, (db * seed.numpy()).sum(0))


@pytest.mark.parametrize(
    "name, expected",
    [
        ("hypot", (0.6, 0.128, -0.04608)),
        ("atan2", (0.16, -0.0384, 0.005632)),
    ],
)
def test_scalar_operands_and_higher_order_coefficients(name, expected):
    x = Tensor(3.0)

    def f(t):
        return getattr(t, name + "_scalar")(4.0)

    p = make_ir(f, x)
    assert p(x).item() == getattr(x, name)(4.0).item()
    g = f
    for reference in expected:
        g = grad(g)
        p = p.grad()
        assert g(x).item() == pytest.approx(reference, rel=1e-13)
        assert p(x)[0].item() == pytest.approx(reference, rel=1e-13)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", ["atan2", "hypot"])
def test_normalization_handles_finite_extremes_and_marks_singular_inputs(name, dtype):
    info = np.finfo(dtype)
    x = Tensor.from_numpy(
        np.array(
            [info.max, info.tiny, info.smallest_subnormal, 0.0, np.inf, np.nan],
            dtype=dtype,
        )
    )

    def loss(a, b):
        return getattr(a, name)(b).sum()

    p = make_ir(loss, x, x)
    for result in (grad(loss, (0, 1))(x, x), p.grad()(x, x), p.grad().compile()(x, x)):
        for i, g in enumerate(result):
            d = g.numpy()
            if name == "hypot":
                np.testing.assert_allclose(d[:3], 1 / np.sqrt(2), rtol=2e-6)
            else:
                sign = 1 if i == 0 else -1
                np.testing.assert_allclose(d[:2] * x.numpy()[:2], sign * 0.5, rtol=2e-6)
                assert d[2] == sign * np.inf
            assert np.isnan(d[3:]).all()


@pytest.mark.parametrize("name", ["atan2", "hypot"])
def test_registry_and_empty_broadcast(name):
    op = Primitive(name)
    registry = PrimitiveRegistry()
    for transform in (
        "infer",
        "execute",
        "grad",
        "linearize",
        "jvp",
        "vjp",
        "vmap",
        "compile",
    ):
        cap = registry.query(op, [TensorSpec(())] * 2, transform)
        assert cap.supported, cap.restriction
    x = Tensor.zeros((0, 1), dtype="float64")
    b = Tensor.ones((3,), dtype="float64")
    p = make_ir(lambda a, b: getattr(a, name)(b), x, b)
    result, linear = p.linearize()(x, b)
    assert result.shape == (0, 3)
    dx, db = linear.transpose()(result)
    assert dx.shape == x.shape
    np.testing.assert_array_equal(db.numpy(), np.zeros(3))
