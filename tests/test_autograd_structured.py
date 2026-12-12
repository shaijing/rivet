"""Structured matrices read only the declared triangle, including in the VJP."""

from itertools import product

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, vjp


def tensor(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim < 2:
        return Tensor.from_numpy(a)
    return Tensor.from_numpy(a.swapaxes(-1, -2).copy()).t()


def check_hessian(fn, a, b, seed):
    x, y, g = map(tensor, (a, b, seed))
    rng = np.random.default_rng(723)
    v, w = tensor(rng.normal(size=a.shape)), tensor(rng.normal(size=b.shape))

    def energy(t, u):
        return (fn(t, u) * g).sum()

    first = grad(energy, (0, 1))

    def projected(t, u):
        dx, dy = first(t, u)
        return (dx * v).sum() + (dy * w).sum()

    second = grad(projected, (0, 1))(x, y)
    for step in (1e-5, 1e-6):
        plus = (x + step * v, y + step * w)
        minus = (x - step * v, y - step * w)
        slope = (energy(*plus).item() - energy(*minus).item()) / (2 * step)
        np.testing.assert_allclose(projected(x, y).item(), slope, rtol=1e-7, atol=1e-8)
        for h, p, m in zip(second, first(*plus), first(*minus), strict=True):
            np.testing.assert_allclose(
                h.numpy(), (p.numpy() - m.numpy()) / (2 * step), rtol=1e-7, atol=1e-8
            )
    return tuple(z.numpy() for z in first(x, y))


@pytest.mark.parametrize(
    ("op", "side", "upper", "transpose", "unit"),
    list(
        product(
            ["triangular_solve", "triangular_matmul"],
            ["left", "right"],
            [False, True],
            [False, True],
            [False, True],
        )
    ),
)
def test_triangles_and_ignored_nans(op, side, upper, transpose, unit):
    a = np.array([[2.0, 0.4, 0.3], [-0.5, 1.5, 0.4], [0.7, 0.1, 1.8]])
    triangle = np.triu if upper else np.tril
    k = int(unit) * (1 if upper else -1)
    a = np.where(triangle(np.ones_like(a), k) == 1, a, np.nan)
    m = triangle(a, k) + np.eye(3) * int(unit)
    if transpose:
        m = m.T
    shape = (3, 2) if side == "left" else (2, 3)
    b = np.arange(1.0, 7.0).reshape(shape) / 3
    g = np.arange(-4.0, 2.0).reshape(shape) / 5
    kwargs = {
        "upper": upper,
        "side": side,
        "unit_diagonal": unit,
        "transpose": transpose,
    }

    def f(x, y):
        return getattr(linalg, op)(x, y, **kwargs)

    da, db = check_hessian(f, a, b, g)
    solve = op == "triangular_solve"
    if side == "left":
        y = np.linalg.solve(m, b) if solve else m @ b
        db_ref = np.linalg.solve(m.T, g) if solve else m.T @ g
        dm = -db_ref @ y.T if solve else g @ b.T
    else:
        y = np.linalg.solve(m.T, b.T).T if solve else b @ m
        db_ref = np.linalg.solve(m, g.T).T if solve else g @ m.T
        dm = -y.T @ db_ref if solve else b.T @ g
    np.testing.assert_allclose(
        f(tensor(a), tensor(b)).numpy(), y, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        da, triangle(dm.T if transpose else dm, k), rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(db, db_ref, rtol=1e-13, atol=1e-14)
    assert (da[np.isnan(a)] == 0).all()


@pytest.mark.parametrize(
    ("side", "upper"), list(product(["left", "right"], [False, True]))
)
def test_symmetric_triangular_storage(side, upper):
    triangle = np.triu if upper else np.tril
    k = 1 if upper else -1
    a = np.array([[2.0, 3.0, 4.0], [-1.0, 7.0, 8.0], [0.4, 0.5, -2.0]])
    a = np.where(triangle(np.ones_like(a)) == 1, a, np.nan)
    m = triangle(a) + triangle(a, k).T
    shape = (3, 2) if side == "left" else (2, 3)
    b = np.arange(1.0, 7.0).reshape(shape) / 3
    g = np.arange(-4.0, 2.0).reshape(shape) / 5
    f = lambda x, y: linalg.symmetric_matmul(x, y, upper=upper, side=side)
    da, db = check_hessian(f, a, b, g)
    dm = g @ b.T if side == "left" else b.T @ g
    np.testing.assert_allclose(
        da, triangle(dm) + triangle(dm.T, k), rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        db, m @ g if side == "left" else g @ m, rtol=1e-13, atol=1e-14
    )
    if side == "left":
        check_hessian(
            lambda x, y: linalg.symmetric_mv(x, y, upper=upper), a, b[:, 0], g[:, 0]
        )
        check_hessian(
            lambda x, y: linalg.triangular_mv(x, y, upper=upper), a, b[:, 0], g[:, 0]
        )


@pytest.mark.parametrize(
    ("side", "vector"), list(product(["left", "right"], [False, True]))
)
def test_triangular_broadcasted_solve(side, vector):
    rng = np.random.default_rng(882)
    a = rng.uniform(-0.2, 0.2, (2, 1, 3, 3)) + np.eye(3) * 1.5
    shape = (3, 3) if vector else ((3, 3, 2) if side == "left" else (3, 2, 3))
    b = rng.normal(size=shape)
    seed = rng.normal(size=(2, *shape))
    solver = (
        linalg.batch_triangular_solve_vector
        if vector
        else linalg.batch_triangular_solve
    )
    fn = lambda x, y: solver(x, y, upper=True, transpose=True, side=side)
    check_hessian(fn, a, b, seed)


def test_cross_broadcast_and_axes():
    rng = np.random.default_rng(72)
    a = rng.normal(size=(2, 3, 1))
    b = rng.normal(size=(3, 4))
    seed = rng.normal(size=(2, 3, 4))
    da, db = check_hessian(lambda x, y: x.cross(y, -2), a, b, seed)
    np.testing.assert_allclose(
        da, np.cross(b, seed, axis=-2).sum(-1, keepdims=True), rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        db, np.cross(seed, a, axis=-2).sum(0), rtol=1e-13, atol=1e-14
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_covariance_axes_and_centering(dtype, axis):
    rng = np.random.default_rng(314)
    data = rng.normal(size=(3, 4, 5)).astype(dtype)
    x = Tensor.from_numpy(data)
    canonical = np.moveaxis(data.astype("float64"), axis, -2)
    centered = canonical - canonical.mean(axis=-2, keepdims=True)
    covariance = x.cov(axis, correction=2)
    s = rng.normal(size=covariance.shape).astype(dtype)
    seed = Tensor.from_numpy(s)
    d = canonical.shape[-2] - 2

    def f(t):
        return (t.cov(axis, correction=2) * seed).sum()

    dx = grad(f)
    h = rng.normal(size=data.shape).astype(dtype)
    hv = grad(lambda t: (dx(t) * Tensor.from_numpy(h)).sum())(x)

    def expected(c):
        return np.moveaxis(
            c @ (s.astype("float64") + s.swapaxes(-1, -2).astype("float64")) / d,
            -2,
            axis,
        )

    tol = 2e-6 if dtype == "float32" else 1e-13
    np.testing.assert_allclose(dx(x).numpy(), expected(centered), rtol=tol, atol=tol)
    v = np.moveaxis(h.astype("float64"), axis, -2)
    np.testing.assert_allclose(
        hv.numpy(), expected(v - v.mean(-2, keepdims=True)), rtol=tol, atol=tol
    )


@pytest.mark.parametrize("op", ["solve", "triangular", "symmetric", "cross", "cov"])
@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_projected_gradients_match_frameworks(op, framework):
    rng = np.random.default_rng(790)
    a = rng.uniform(-0.2, 0.2, (3, 3)) + 2 * np.eye(3)
    b, g, h, k = rng.normal(size=(4, 3, 3))

    def operation(x, y):
        if op == "solve":
            return linalg.triangular_solve(
                x, y, side="right", upper=True, transpose=True
            )
        if op == "triangular":
            return linalg.triangular_matmul(x, y, upper=True, unit_diagonal=True)
        if op == "symmetric":
            return linalg.symmetric_matmul(x, y)
        if op == "cross":
            return x.cross(y, 0)
        return (x + y).cov(0)

    def loss(x, y):
        return (operation(x, y) * tensor(g)).sum()

    first = grad(loss, (0, 1))

    def projection(x, y):
        dx, dy = first(x, y)
        return (dx * tensor(h) + dy * tensor(k)).sum()

    args = tensor(a), tensor(b)
    actual = (*first(*args), *grad(projection, (0, 1))(*args))
    if framework == "torch":
        torch = pytest.importorskip("torch")
        x, y = [torch.tensor(z, requires_grad=True) for z in (a, b)]
        if op == "solve":
            z = torch.linalg.solve_triangular(x.T, y, upper=False, left=False)
        elif op == "triangular":
            z = (x.triu(1) + torch.eye(3)) @ y
        elif op == "symmetric":
            z = (x.tril() + x.tril(-1).T) @ y
        elif op == "cross":
            z = torch.linalg.cross(x, y, dim=0)
        else:
            z = torch.cov((x + y).T)
        dx, dy = torch.autograd.grad(
            (z * torch.tensor(g)).sum(), (x, y), create_graph=True
        )
        hv = torch.autograd.grad(
            (dx * torch.tensor(h) + dy * torch.tensor(k)).sum(), (x, y)
        )
        expected = [q.detach().numpy() for q in (dx, dy, *hv)]
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():

            def energy(x, y):
                if op == "solve":
                    z = jax.lax.linalg.triangular_solve(
                        x, y, left_side=False, lower=False, transpose_a=True
                    )
                elif op == "triangular":
                    z = (jnp.triu(x, 1) + jnp.eye(3)) @ y
                elif op == "symmetric":
                    z = (jnp.tril(x) + jnp.tril(x, -1).T) @ y
                elif op == "cross":
                    z = jnp.cross(x, y, axis=0)
                else:
                    z = jnp.cov((x + y).T)
                return (z * g).sum()

            d = jax.grad(energy, (0, 1))

            def projected(x, y):
                dx, dy = d(x, y)
                return (dx * h + dy * k).sum()

            args = jnp.asarray(a), jnp.asarray(b)
            expected = (*d(*args), *jax.grad(projected, (0, 1))(*args))
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value.numpy(), reference, rtol=1e-12, atol=1e-14)


def test_singular_input_and_empty_axes():
    a = tensor([[1.0, 0.0], [1.0, 0.0]]).require_grad()
    b = tensor([3.0, 2.0])
    with pytest.raises(RuntimeError, match="singular|zero"):
        linalg.triangular_solve(a, b)
    assert a.grad is None
    _, pull = vjp(lambda t: linalg.triangular_solve(t, b, unit_diagonal=True), a)
    np.testing.assert_array_equal(
        pull(tensor([1.0, 1.0])).numpy(), [[0.0, 0.0], [-3.0, 0.0]]
    )
    x = Tensor.ones((0, 3), dtype="float64")
    y = tensor([1.0, 2.0, 3.0]).require_grad()
    x.cross(y).sum().backward()
    np.testing.assert_array_equal(y.grad.numpy(), np.zeros(3))
    with pytest.raises(RuntimeError, match="requires"):
        a.cov(correction=2)


def test_covariance_keeps_small_deviations_at_large_offsets():
    a = tensor([[0.0, 0.125, 0.5], [0.25, 0.0, -0.125]])
    df = grad(lambda t: t.cov().square().sum())
    np.testing.assert_array_equal(df(a).numpy(), df(a + 1e15).numpy())
