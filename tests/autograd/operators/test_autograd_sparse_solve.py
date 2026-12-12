"""CSR structure stays fixed while every stored value gets its own derivative."""

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, linearize, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("width", [1, 3])
def test_csr_value_and_rhs_derivatives(dtype, transpose, width):
    # Unsorted duplicate values in the first row; a zero first diagonal
    # forces a row pivot. There is fill-in in the elimination.
    columns = np.array([2, 1, 1, 0, 1, 0, 2], np.int32)
    ptr = np.array([0, 3, 5, 7], np.int64)
    rows = np.repeat(np.arange(3), np.diff(ptr))
    values = np.array([1, 3, -1, 3, 1, 1, 4], dtype=dtype)
    dvalues = np.arange(-3, 4, dtype=dtype)
    b = np.arange(1, 3 * width + 1, dtype=dtype).reshape(3, width)
    db = np.full_like(b, -1.25)
    seed = np.flip(b, axis=0).copy()

    def matrix(v):
        a = np.zeros((3, 3), dtype=dtype)
        np.add.at(a, (rows, columns), v)
        return a.T if transpose else a

    def rhs(t):
        return t[:, 0].copy() if width == 1 else t

    def solve(x, y):
        return linalg.sparse_solve(x, columns, ptr, y, transpose=transpose)

    def check(actual, expected):
        tol = 4e-6 if dtype == "float32" else 2e-13
        assert actual.dtype == dtype and actual.shape == expected.shape
        np.testing.assert_allclose(actual.numpy(), expected, rtol=tol, atol=tol)

    a = matrix(values)
    reference = np.linalg.solve(a, b)
    tangent = np.linalg.solve(a, db - matrix(dvalues) @ reference)
    adjoint = np.linalg.solve(a.T, seed)
    full = -adjoint @ reference.T
    partials = (full.T if transpose else full)[rows, columns]
    x, y = Tensor.from_numpy(values), Tensor.from_numpy(rhs(b))
    g = Tensor.from_numpy(rhs(seed))
    value, push = linearize(solve, x, y)
    _, pull = vjp(solve, x, y)
    check(value, rhs(reference))
    check(push(Tensor.from_numpy(dvalues), Tensor.from_numpy(rhs(db))), rhs(tangent))
    for dv, drhs in (pull(g), push.transpose(g)):
        check(dv, partials)
        check(drhs, rhs(adjoint))
        assert dv.numpy()[1] == dv.numpy()[2]


def test_sparse_scalar_system_preserves_mixed_derivatives():
    cols = Tensor([0], dtype="int64")
    ptr = Tensor([0, 1], dtype="int32")

    def f(v, b):
        return linalg.sparse_solve(v, cols, ptr, b).sum()

    v, b = Tensor([2.0]), Tensor([3.0])
    dv = grad(f)
    da, db = grad(lambda a, rhs: dv(a, rhs).sum(), (0, 1))(v, b)
    np.testing.assert_array_equal(da.numpy(), [0.75])
    np.testing.assert_array_equal(db.numpy(), [-0.25])


def test_empty_singular_and_malformed_csr():
    x = np.array([], np.float64)
    assert linalg.sparse_solve(x, np.array([], np.int64), np.array([0]), x).shape == (
        0,
    )
    cols = np.array([0, 1])
    ptr = np.array([0, 1, 2])
    v = np.ones(2)
    assert isinstance(linalg.sparse_solve(v, cols, ptr, v), np.ndarray)
    for invalid in [
        np.array([1, 1, 2]),
        np.array([0, 3, 2]),
        np.array([0, 1, 1]),
        ptr.astype(float),
    ]:
        with pytest.raises(RuntimeError, match="row_ptr"):
            linalg.sparse_solve(v, cols, invalid, v)
    with pytest.raises(RuntimeError, match="pivot"):
        linalg.sparse_solve(v, cols * 0, ptr, v)
    with pytest.raises(RuntimeError, match="nonfinite"):
        linalg.sparse_solve(np.array([1.0, np.inf]), cols, ptr, v)
