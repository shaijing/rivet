"""Direct and transposed matrix maps, checked with NumPy basis vectors."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import linear_transpose, linearize, make_ir


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("lhs", "rhs"),
    [
        ((3,), (3,)),
        ((3,), (3, 4)),
        ((2, 3), (3,)),
        ((2, 3), (3, 4)),
        ((3,), (2, 3, 4)),
        ((2, 4, 3), (3,)),
        ((2, 1, 4, 3), (1, 3, 3, 2)),
    ],
)
def test_shared_matrix_output_and_permuted_view(dtype, lhs, rhs):
    def tensor(x):
        return Tensor(x.tolist(), dtype=dtype)

    def check(actual, expected):
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual.numpy(), expected, strict=True)

    rng = np.random.default_rng(42)

    def values(shape):
        return rng.integers(-3, 4, size=shape).astype(dtype)

    a, b, da, db = values(lhs), values(rhs), values(lhs), values(rhs)
    primal = a @ b
    rows = 1 if primal.size == 1 else 2
    shape = (rows, primal.size // rows)

    def f(x, y):
        z = x @ y
        return z, z.reshape(shape).permute((1, 0))

    g, h = values(primal.shape), values(shape[::-1])
    dy = da @ b + a @ db
    combined = g + h.T.reshape(primal.shape)

    # Each entry of the adjoint is the scalar pairing with one basis image.
    # Using NumPy's forward matmul avoids reimplementing batch reductions.
    def adjoint(dims, apply):
        result = np.empty(dims, dtype=dtype)
        basis = np.zeros_like(result)
        for index in np.ndindex(dims):
            basis[index] = 1
            result[index] = np.sum(combined * apply(basis))
            basis[index] = 0
        return result

    ga = adjoint(lhs, lambda e: e @ b)
    gb = adjoint(rhs, lambda e: a @ e)
    args = tensor(a), tensor(b)
    directions = tensor(da), tensor(db)
    seed = tensor(g), tensor(h)
    y, push = linearize(f, *args)
    pair = make_ir(f, *args).linearize()
    other, staged = pair(*args)
    for raw, view in (y, other):
        check(raw, primal)
        check(view, primal.reshape(shape).T)
    for handle in (staged, push.verified()):
        reverse = linear_transpose(handle)
        left, right = reverse(seed)
        check(left, ga)
        check(right, gb)
        for forward in (handle, linear_transpose(reverse)):
            direct, view = forward(*directions)
            check(direct, dy)
            check(view, dy.reshape(shape).T)


def test_residual_bytes_count_shared_storage_once():
    base = Tensor([[1.0, 2.0]] * 6, dtype="float64")
    a, b = base.narrow(0, 0, 2), base.narrow(0, 2, 2)
    pair = make_ir(lambda x, y: x @ y, a, b).linearize()
    _, first = pair(a, b)
    _, second = pair(a.copy(), b.copy())
    assert len(first.residuals) == 2
    assert first.residual_bytes == first.transpose().residual_bytes == 96
    # copy() preserves the layout and duplicates the complete backing store.
    assert second.residual_bytes == 192
    _, dense = pair(a + a, b + b)
    assert dense.residual_bytes == 64
