import numpy as np
import pytest

from rivet import Tensor, linalg


@pytest.mark.parametrize("offset", [-5, -1, 0, 1, 5])
def test_diagonal_and_triangle_strided_batches(offset):
    a = Tensor.arange(120, dtype="int32").reshape((2, 6, 10))[:, 1::2, 2::2]
    x = a.numpy()
    d = a.diagonal(offset, -1, 1)
    assert d.same_storage(a)
    np.testing.assert_array_equal(d.numpy(), np.diagonal(x, offset, -1, 1))
    np.testing.assert_array_equal(a.trace(offset).numpy(), np.trace(x, offset, 1, 2))
    for op, mask, reference in (
        (a.triu, Tensor.triu_mask, np.triu),
        (a.tril, Tensor.tril_mask, np.tril),
    ):
        expected = reference(x, offset)
        np.testing.assert_array_equal(op(offset).numpy(), expected)
        excluded = mask(x.shape, offset)
        assert excluded.dtype == "uint8"
        np.testing.assert_array_equal(np.where(excluded.numpy(), 0, x), expected)
    np.testing.assert_array_equal(
        a[0, 0].diag(offset).numpy(), np.diag(x[0, 0], offset)
    )


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_vector_statistics_with_low_precision_and_broadcast(dtype):
    a = Tensor([[0, 3], [0, 4], [0, 0]], dtype=dtype).t()
    b = Tensor([1, 0, 0], dtype=dtype)

    def values(t):
        assert t.dtype == dtype
        return t.astype("float64").numpy()

    np.testing.assert_allclose(values(a.vector_norm(keepdim=True)), [[0], [5]])
    np.testing.assert_allclose(values(a.vector_norm(p=1)), [0, 7])
    np.testing.assert_allclose(
        values(a.normalize(eps=0)), [[0, 0, 0], [0.6, 0.8, 0]], rtol=0.005
    )
    np.testing.assert_allclose(values(b.cosine_similarity(a)), [0, 0.6], rtol=0.005)
    np.testing.assert_allclose(values(a.cross(b)), [[0, 0, 0], [0, 0, -4]])
    np.testing.assert_allclose(
        values(a.cov(dim=0)), [[4.5, 6, 0], [6, 8, 0], [0, 0, 0]]
    )


def test_covariance_small_variation_and_invalid_parameters():
    x = 1e15 + np.arange(48, dtype=np.float64).reshape(3, 2, 8)
    a = Tensor.from_numpy(x)
    for correction in [0, 1, 3]:
        expected = np.stack([np.cov(part, ddof=correction) for part in x])
        np.testing.assert_allclose(a.cov(correction=correction).numpy(), expected)
    with pytest.raises(RuntimeError, match="requires"):
        a.cov(correction=8)
    for call in [
        lambda: a.normalize(eps=-1),
        lambda: a.vector_norm(p=np.nan),
        lambda: a.diagonal(dim1=-1, dim2=2),
        lambda: a.cross(a),
    ]:
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_products_and_symmetric_updates(dtype):
    x, y = np.array([[1.0, -3.0], [2.0, 4.0]], dtype=dtype)
    a = np.stack([x, y])
    b = a.T
    batch = np.stack([a, b])
    np.testing.assert_allclose(linalg.dot(x, y), x @ y)
    np.testing.assert_allclose(linalg.outer(x, y), np.outer(x, y))
    np.testing.assert_allclose(linalg.mv(a, x), a @ x)
    np.testing.assert_allclose(linalg.norm(x), np.linalg.norm(x))
    np.testing.assert_allclose(linalg.norm_l1(x), np.abs(x).sum())
    ab = Tensor.from_numpy(batch)
    out = linalg.batch_mv(ab, x, transpose=True)
    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.numpy(), batch.transpose(0, 2, 1) @ x)
    np.testing.assert_allclose(linalg.batch_addmv(a, batch, x, alpha=-1), a - batch @ x)
    np.testing.assert_allclose(linalg.addmv(y, a, x, beta=0.5), 0.5 * y + a @ x)
    np.testing.assert_allclose(linalg.addr(a, x, y), a + np.outer(x, y))
    np.testing.assert_allclose(linalg.matrix_copy(a, transpose=True, alpha=2), 2 * b)
    np.testing.assert_allclose(linalg.gram(a, transpose=True), b @ a)
    sym = np.array([[1, 2], [2, 4]], dtype=dtype)
    np.testing.assert_allclose(linalg.symmetric_matmul(a, b, side="right"), b @ sym)
    np.testing.assert_allclose(linalg.symmetric_mv(a, x), sym @ x)
    np.testing.assert_allclose(linalg.gram_update(a, a), sym + a @ b)
    np.testing.assert_allclose(
        linalg.symmetric_rank1_update(a, x), sym + np.outer(x, x)
    )
    np.testing.assert_allclose(
        linalg.symmetric_rank2_update(a, x, y), sym + np.outer(x, y) + np.outer(y, x)
    )
    np.testing.assert_allclose(
        linalg.symmetric_rank2k_update(a, a, b), sym + a @ a + b @ b
    )
    assert linalg.argmax_abs(x) == 1
    np.testing.assert_allclose(linalg.givens_rotation(3, 4), (0.6, 0.8, 5))
    assert linalg.givens_rotation(np.inf, 4) is None


def test_explicit_matrix_and_vector_batch_solve():
    a = np.array([[2.0, 3.0], [np.nan, 4.0]])
    b = np.array([[1.0, 2.0], [3.0, 4.0]])
    batch = np.stack([a, 2 * a])
    out = linalg.batch_triangular_solve(batch, b, upper=True, side="right")
    assert not out.flags.writeable
    np.testing.assert_allclose(out @ np.triu(batch), np.broadcast_to(b, out.shape))
    vec = linalg.batch_triangular_solve_vector(batch, b, upper=True)
    np.testing.assert_allclose((np.triu(batch) @ vec[..., None])[..., 0], b)
    np.testing.assert_allclose(
        linalg.triangular_mv(a, b[0], upper=True), np.triu(a) @ b[0]
    )
    np.testing.assert_allclose(
        linalg.triangular_matmul(a, b, upper=True, transpose=True), np.triu(a).T @ b
    )
    with pytest.raises(ValueError):
        linalg.symmetric_matmul(a, b, side="middle")
