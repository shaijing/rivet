import numpy as np
import pytest

from rivet import linalg


def test_matmul_accepts_stepped_half_inputs_and_broadcast():
    left = np.arange(30, dtype=np.float16).reshape(1, 3, 10)[..., 1::2]
    right = np.arange(40, dtype=np.float16).reshape(2, 5, 4)[..., ::2]
    result = linalg.matmul(left, right)
    expected = (left.astype(np.float32) @ right.astype(np.float32)).astype(np.float16)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float16
    assert not result.flags.writeable


def test_bfloat16_matmul_rounds_after_fp32_accumulation():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    lhs = np.array([[4096, 1, -4096]], dtype=ml_dtypes.bfloat16)
    rhs = np.ones((3, 1), dtype=ml_dtypes.bfloat16)
    result = linalg.matmul(lhs, rhs)
    assert result.dtype == lhs.dtype
    assert float(result[0, 0]) == 1.0


def test_fused_matrix_products_and_triangular_solve():
    mat = np.array([[2.0, 0.0], [1.0, 4.0]])
    rhs = np.arange(6, dtype=np.float64).reshape(2, 3)
    add = np.full(rhs.shape, np.nan)
    np.testing.assert_array_equal(
        linalg.addmm(add, mat, rhs, beta=0.0), mat @ rhs
    )
    batch = np.stack([mat, 0.5 * mat])
    base = np.full(rhs.shape, 3.0)
    np.testing.assert_allclose(
        linalg.batched_addmm(base, batch, rhs, alpha=2.0, beta=0.5, reduce=True),
        1.5 + 2.0 * (batch @ rhs).sum(axis=0),
    )
    np.testing.assert_allclose(mat @ linalg.triangular_solve(mat, rhs), rhs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lapack_solve_and_symmetric_factors(dtype):
    from rivet import Tensor

    a = np.array([[4, 1], [1, 3]], dtype=dtype)
    saved = a.copy()
    b = np.arange(8, dtype=dtype).reshape(2, 4)[:, ::2]
    tol = 1e-5 if dtype == np.float32 else 1e-12
    for rhs in (b, b[:, 0]):
        got = linalg.solve(a, rhs)
        assert got.dtype == dtype
        np.testing.assert_allclose(got, np.linalg.solve(a, rhs), atol=tol)
        mixed = linalg.solve(Tensor.from_numpy(a), rhs)
        assert isinstance(mixed, Tensor)
        np.testing.assert_allclose(mixed.numpy(), got, atol=tol)
    t = Tensor.from_numpy(a)
    np.testing.assert_allclose(t.solve(t).numpy(), np.eye(2), atol=tol)
    np.testing.assert_allclose(t.inv().numpy(), np.linalg.inv(a), atol=tol)
    np.testing.assert_allclose(linalg.inv(a), np.linalg.inv(a), atol=tol)
    np.testing.assert_allclose(linalg.det(a), np.linalg.det(a), atol=tol)
    assert t.det().numpy().shape == ()
    lower = linalg.cholesky(a)
    np.testing.assert_allclose(lower, np.linalg.cholesky(a), atol=tol)
    np.testing.assert_allclose(t.cholesky().numpy(), lower, atol=tol)
    w, v = linalg.eigh(a)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(a), atol=tol)
    np.testing.assert_allclose((v * w) @ v.T, a, atol=tol)
    assert all(isinstance(y, Tensor) for y in t.eigh())
    np.testing.assert_array_equal(t.numpy(), saved)
    np.testing.assert_array_equal(a, saved)


@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (1, 4), (4, 1)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lapack_reduced_factors_of_strided_matrices(shape, dtype):
    from rivet import Tensor

    a = np.random.default_rng(19).normal(size=shape).astype(dtype)
    t = Tensor.from_numpy(a.T.copy()).t()
    tol = 1e-5 if dtype == np.float32 else 1e-12
    k = min(shape)
    q, r = linalg.qr(a)
    np.testing.assert_allclose(q.T @ q, np.eye(k), atol=tol)
    np.testing.assert_allclose(q @ r, a, atol=tol)
    np.testing.assert_array_equal(r, np.triu(r))
    u, s, vt = linalg.svd(a)
    np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), atol=tol)
    np.testing.assert_allclose((u * s) @ vt, a, atol=tol)
    tq, tr = t.qr()
    tu, ts, tvt = t.svd()
    np.testing.assert_allclose(tq.numpy() @ tr.numpy(), a, atol=tol)
    np.testing.assert_allclose((tu.numpy() * ts.numpy()) @ tvt.numpy(), a, atol=tol)
    np.testing.assert_array_equal(t.numpy(), a)


def test_lapack_errors_preserve_inputs():
    from rivet import Tensor

    a = Tensor.from_numpy(np.array([[1., 2.], [2., 4.]]))
    b = Tensor.eye(2, dtype="float64")
    with pytest.raises(RuntimeError, match="zero pivot"):
        a.solve(b)
    with pytest.raises(RuntimeError, match="zero pivot"):
        a.inv()
    with pytest.raises(RuntimeError, match="positive definite"):
        a.cholesky()
    with pytest.raises(ValueError, match="RHS shape"):
        a.solve(Tensor.eye(3, dtype="float64"))
    assert a.det().numpy() == 0
    np.testing.assert_array_equal(a.numpy(), [[1, 2], [2, 4]])
    np.testing.assert_array_equal(b.numpy(), np.eye(2))


def test_lu_returns_permutation_and_reduced_factors():
    a = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [3.0, 0.0, 0.0]])
    p, lower, upper = linalg.lu(a[:, :2])
    assert (p.shape, lower.shape, upper.shape) == ((3, 3), (3, 2), (2, 2))
    np.testing.assert_allclose(p @ lower @ upper, a[:, :2])


def test_openblas_info():
    model, threads = linalg.openblas_info()
    assert model in {"serial", "pthread", "openmp"}
    assert threads == 1
