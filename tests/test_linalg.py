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
