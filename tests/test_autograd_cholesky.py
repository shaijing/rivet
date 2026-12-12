"""Cholesky follows the selected storage triangle in both AD directions."""

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, jvp, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("upper", [False, True])
def test_selected_triangle_and_broadcast_rhs(dtype, upper):
    def matrix(values):
        x = Tensor(values, dtype=dtype)
        return x.t() if upper else x

    def factor(a):
        return linalg.cholesky(a, upper=upper)

    x = matrix([[4, np.nan], [2, 10]])
    d = matrix([[4, np.nan], [3, 8]])
    g = matrix([[2, np.nan], [4, 6]])
    l, dl = jvp(factor, x, d)
    dx = vjp(factor, x)[1](g)
    for actual, expected in [
        (l, [[2, 0], [1, 3]]),
        (dl, [[1, 0], [1, 1]]),
        (dx, [[0.25, 0], [1, 1]]),
    ]:
        np.testing.assert_allclose(actual.numpy(), matrix(expected).numpy(), rtol=1e-6)
    rhs = Tensor([6, 12], dtype=dtype)
    for shape, vector in [((2,), True), ((3, 2), True), ((3, 2, 2), False)]:
        b = rhs if vector else rhs.unsqueeze(1)
        out = linalg.cholesky_solve(
            l, b.broadcast_to(shape), upper=upper, vector=vector
        )
        np.testing.assert_allclose(out.numpy(), np.ones(shape), rtol=1e-6)
    np.testing.assert_array_equal(linalg.cholesky(x.numpy(), upper=upper), l.numpy())


def test_batch_location_and_nonpositive_pivot():
    x = Tensor([[[1.0, 0], [0, 1]], [[4, 0], [2, 1]]])
    with pytest.raises(RuntimeError, match="batch 1.*pivot 1"):
        linalg.cholesky(x)
    for shape in [(0, 2, 2), (3, 0, 0)]:
        empty = Tensor.zeros(shape)
        assert grad(lambda a: linalg.cholesky(a).sum())(empty).shape == shape


def test_solve_mixed_derivatives_against_jax():
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        jnp = jax.numpy
        a = np.array([[[4.0, 0], [1, 3]], [[5, 0], [-2, 7]]])
        b = np.array([0.5, -2.0])

        def ref(x, rhs):
            sym = jnp.tril(x) + jnp.swapaxes(jnp.tril(x, -1), -1, -2)
            return jnp.square(jnp.linalg.solve(sym, rhs)).sum()

        def loss(x, rhs):
            l = linalg.cholesky(x)
            return linalg.cholesky_solve(l, rhs).square().sum()

        def mixed(f, differentiate):
            return differentiate(
                lambda x, rhs: differentiate(f)(x, rhs).sum(), argnums=1
            )

        args = (Tensor.from_numpy(a), Tensor.from_numpy(b))
        jac = grad(loss, argnums=(0, 1))(*args)
        expected = jax.grad(ref, argnums=(0, 1))(a, b)
        for dx, dy in zip(jac, expected, strict=True):
            np.testing.assert_allclose(dx.numpy(), dy, atol=1e-12)
        np.testing.assert_allclose(
            mixed(loss, grad)(*args).numpy(), mixed(ref, jax.grad)(a, b), atol=1e-12
        )
