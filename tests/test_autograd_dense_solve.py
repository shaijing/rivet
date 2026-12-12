"""Dense LU solves and implicit derivatives over strided broadcast inputs."""

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, jvp, linearize, vjp


def strided(values):
    return Tensor.from_numpy(values.swapaxes(-1, -2).copy()).t()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_solve_broadcast_forward_and_adjoint(dtype, transpose, vector):
    rng = np.random.default_rng(154)
    a = np.array(
        [
            [[[0.0, 2.0, 1.0], [3.0, 1.0, 2.0], [1.0, -1.0, 4.0]]],
            [[[5.0, -2.0, 1.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]]],
        ],
        dtype=dtype,
    )
    b = rng.normal(size=(1, 4, 3, 1 if vector else 2)).astype(dtype)
    da = rng.normal(size=a.shape).astype(dtype)
    db = rng.normal(size=b.shape).astype(dtype)
    matrix = a.swapaxes(-1, -2) if transpose else a
    delta = da.swapaxes(-1, -2) if transpose else da
    value = np.linalg.solve(matrix, b)
    direction = np.linalg.solve(matrix, db - delta @ value)
    seed = rng.normal(size=value.shape).astype(dtype)
    rhs_grad = np.linalg.solve(matrix.swapaxes(-1, -2), seed)
    matrix_grad = -rhs_grad @ value.swapaxes(-1, -2)
    if transpose:
        matrix_grad = matrix_grad.swapaxes(-1, -2)

    def rhs(x):
        return x[..., 0] if vector else x

    def op(x, y):
        return linalg.solve(x, y, transpose=transpose, vector=vector)

    def check(t, expected):
        tol = 5e-6 if dtype == "float32" else 2e-13
        assert t.dtype == dtype and t.shape == expected.shape
        np.testing.assert_allclose(t.numpy(), expected, rtol=tol, atol=tol)

    x, y = strided(a), strided(rhs(b))
    d = (strided(da), strided(rhs(db)))
    out, linear = linearize(op, x, y)
    check(out, rhs(value))
    check(linear(*d), rhs(direction))
    _, pull = vjp(op, x, y)
    g = strided(rhs(seed))
    for gx, gy in [pull(g), linear.transpose(g)]:
        check(gx, matrix_grad.sum(axis=1, keepdims=True))
        check(gy, rhs(rhs_grad.sum(axis=0, keepdims=True)))


def test_higher_solve_derivatives_and_pivoting():
    a = Tensor([[0.0, 2.0], [1.0, 3.0]])
    b = Tensor([4.0, 7.0])

    def loss(x, y):
        return linalg.solve(x, y).square().sum()

    first = grad(loss, (0, 1))
    u = Tensor([[0.3, -1.0], [1.5, 0.25]])
    v = Tensor([0.2, -0.7])

    def projected(x, y):
        dx, dy = first(x, y)
        return (u * dx).sum() + (v * dy).sum()

    second = grad(projected, (0, 1))(a, b)
    step = 1e-5
    plus, minus = first(a + step * u, b + step * v), first(a - step * u, b - step * v)
    for h, p, m in zip(second, plus, minus, strict=True):
        np.testing.assert_allclose(
            h.numpy(), (p.numpy() - m.numpy()) / (2 * step), rtol=1e-7, atol=1e-7
        )
    np.testing.assert_array_equal(linalg.solve(a, b).numpy(), [1.0, 2.0])


def test_det_slogdet_inverse_against_numpy_and_batched_derivatives():
    a = np.array([[[0.0, 2.0], [1.0, 3.0]], [[3.0, 1.0], [1.0, 2.0]]])
    x = strided(a)
    inv = np.linalg.inv(a)
    np.testing.assert_allclose(linalg.inverse(a), inv)
    np.testing.assert_allclose(linalg.inverse(x).numpy(), inv)
    np.testing.assert_allclose(linalg.det(a), np.linalg.det(a))
    s, y = linalg.slogdet(x)
    sign, log = np.linalg.slogdet(a)
    np.testing.assert_array_equal(s.numpy(), sign)
    np.testing.assert_allclose(y.numpy(), log)
    for f, coeff in [
        (linalg.det, np.linalg.det(a)),
        (lambda u: linalg.slogdet(u)[1], np.ones(2)),
    ]:
        _, pull = vjp(f, x)
        seed = Tensor([2.0, -3.0])
        np.testing.assert_allclose(
            pull(seed).numpy(),
            inv.swapaxes(-1, -2) * (coeff * seed.numpy())[:, None, None],
        )
    delta = Tensor.ones(x.shape, dtype=x.dtype)
    _, tangent = jvp(linalg.inverse, x, delta)
    np.testing.assert_allclose(tangent.numpy(), -inv @ delta.numpy() @ inv)


def test_singular_det_keeps_its_polynomial_derivative_but_solve_fails():
    singular = Tensor([[1.0, 2.0], [2.0, 4.0]])
    np.testing.assert_array_equal(
        grad(linalg.det)(singular).numpy(), [[4, -2], [-2, 1]]
    )
    second = grad(lambda t: grad(linalg.det)(t).sum())(singular)
    np.testing.assert_array_equal(second.numpy(), [[1, -1], [-1, 1]])
    sign, log = linalg.slogdet(singular)
    assert sign.item() == 0 and log.item() == -np.inf
    with pytest.raises(RuntimeError, match="pivot"):
        grad(lambda t: linalg.slogdet(t)[1])(singular)
    with pytest.raises(RuntimeError, match="batch 1"):
        linalg.inverse(np.stack([np.eye(2), singular.numpy()]))


def test_empty_systems_and_balanced_determinant():
    a = np.empty((3, 0, 0))
    np.testing.assert_array_equal(linalg.det(a), np.ones(3))
    np.testing.assert_array_equal(linalg.slogdet(a)[1], np.zeros(3))
    assert linalg.solve(a, np.empty((0,))).shape == (3, 0)
    assert linalg.inverse(a).shape == (3, 0, 0)
    assert linalg.det(np.diag([1e200, 1e200, 1e-200, 1e-200])).item() == pytest.approx(
        1.0
    )
