"""Non-square derivatives, mixed blocks and large matrix-free contractions."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    hessian,
    hessian_operator,
    hvp,
    jacfwd,
    jacobian,
    jacobian_operator,
    jacrev,
)


def mapping(a, b):
    return (a @ b).square()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("chunk", [1, 4, 32])
def test_squared_matrix_vector_derivatives_across_partial_tiles(dtype, chunk):
    a = np.array([[1, 2, 3], [-2, 0, 4]], dtype=dtype)
    b = np.array([2, 1, -1], dtype=dtype)
    xs = Tensor.from_numpy(a), Tensor.from_numpy(b)

    # Write derivatives of u=Ab in a single coordinate system [vec(A), b].
    u = a @ b
    du = np.zeros((2, 9), dtype=dtype)
    du[:, 6:] = a
    d2u = np.zeros((2, 9, 9), dtype=dtype)
    for i, j in np.ndindex(a.shape):
        p, q = i * 3 + j, 6 + j
        du[i, p] = b[j]
        d2u[i, p, q] = d2u[i, q, p] = 1
    first = 2 * u[:, None] * du
    second = 2 * (du[:, :, None] * du[:, None, :] + u[:, None, None] * d2u)
    coordinates = (slice(0, 6), slice(6, 9))
    for transform in (jacfwd, jacrev, jacobian):
        blocks = transform(mapping, (0, 1), chunk_size=chunk)(*xs)
        for i, rows in enumerate(coordinates):
            expected = first[:, rows].reshape(2, *xs[i].shape)
            np.testing.assert_array_equal(blocks[i].numpy(), expected, strict=True)

    with pytest.raises(ValueError, match="max_bytes"):
        hessian(mapping, (0, 1), chunk_size=chunk, max_bytes=second.nbytes - 1)(*xs)
    blocks = hessian(mapping, (0, 1), chunk_size=chunk, max_bytes=second.nbytes)(*xs)
    for i, rows in enumerate(coordinates):
        for j, cols in enumerate(coordinates):
            expected = second[:, rows, cols].reshape(2, *xs[i].shape, *xs[j].shape)
            np.testing.assert_array_equal(blocks[i][j].numpy(), expected, strict=True)

    def loss(a, b):
        return mapping(a, b).sum()

    direction = np.arange(-4, 5, dtype=dtype)
    v = (
        Tensor.from_numpy(direction[:6].reshape(a.shape)),
        Tensor.from_numpy(direction[6:]),
    )
    expected = second.sum(0) @ direction
    operator = hessian_operator(loss, *xs)
    for action in (hvp(loss, xs, v), operator(*v), operator.transpose(v)):
        for i, rows in enumerate(coordinates):
            np.testing.assert_array_equal(
                action[i].numpy(), expected[rows].reshape(xs[i].shape), strict=True
            )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_large_rectangular_jacobian_and_coupled_hessian_do_not_sweep_a_basis(dtype):
    # The F32 Jacobian alone would exceed 32 GiB. A row couples two variables,
    # so the Hessian action cannot be implemented as a diagonal scaling.
    n = 65_537
    x = Tensor.ones((n, 2), dtype=dtype)
    v = Tensor([2, -3], dtype=dtype).broadcast_to(x.shape)

    def reduce_rows(t):
        return t.sum(1)

    def loss(t):
        return reduce_rows(t).square().sum()

    with pytest.raises(ValueError, match="max_bytes"):
        hessian(loss, max_bytes=1 << 30)(x)
    jac = jacobian_operator(reduce_rows, x)
    hes = hessian_operator(loss, x)
    jv, js = jac.apply_with_stats(v)
    hv, hs = hes.apply_with_stats(v)
    for stats in (js, hs):
        assert stats.direct > 0
        assert stats.basis_rows == 0
        assert not stats.local_transposes
    np.testing.assert_array_equal(jv.numpy(), -np.ones(n, dtype=dtype), strict=True)
    (jt,) = jac.transpose(Tensor.ones((n,), dtype=dtype))
    np.testing.assert_array_equal(
        jt.numpy(), np.ones(x.shape, dtype=dtype), strict=True
    )
    for result in (hv, hes.transpose(v)[0], hvp(loss, x, v)):
        np.testing.assert_array_equal(
            result.numpy(), np.full(x.shape, -2, dtype=dtype), strict=True
        )
