"""Independent dense, directional and structural checks for curvature APIs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    CurvatureOperator,
    SparseDerivative,
    SparsityPattern,
    fisher_operator,
    fisher_vector_product,
    gauss_newton_operator,
    gauss_newton_product,
    grad,
    sparse_hessian,
    sparse_jacobian,
)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nonlinear_dense_products_reuse_and_thread_safety(dtype):
    rng = np.random.default_rng(809)
    a = rng.normal(size=(6, 4)).astype(dtype)
    x, v = rng.normal(size=(2, 4)).astype(dtype)
    matrix, point, d = map(Tensor.from_numpy, (a, x, v))
    calls = []

    def residual(t):
        calls.append(1)
        return (matrix @ t).sin()

    op = gauss_newton_operator(residual, point)
    assert isinstance(op, CurvatureOperator)
    j = np.cos(a @ x)[:, None] * a
    expected = j.T @ j @ v
    tol = 2e-5 if dtype == "float32" else 1e-11

    def check(t, value):
        assert t.dtype == dtype
        np.testing.assert_allclose(t.numpy(), value, rtol=tol, atol=tol)

    with ThreadPoolExecutor(4) as pool:
        for i, result in enumerate(pool.map(lambda n: op(n * d), range(8))):
            check(result, i * expected)
    assert len(calls) == 1
    check(gauss_newton_product(residual, point, d), expected)
    check(fisher_operator(residual, point).apply(d), expected / 6)
    check(fisher_vector_product(residual, point, d), expected / 6)
    y = np.sin(a @ x).reshape(2, 3)
    p = np.exp(y) / np.exp(y).sum(1, keepdims=True)
    exact = (
        sum(
            jr.T @ (np.diag(pr) - np.outer(pr, pr)) @ jr
            for jr, pr in zip(j.reshape(2, 3, 4), p, strict=True)
        )
        / 2
    )

    def logits(t):
        return residual(t).reshape((2, 3))

    check(fisher_vector_product(logits, point, d, mode="categorical"), exact @ v)
    check(fisher_operator(logits, point, mode="categorical")(d), exact @ v)
    with pytest.raises(Exception, match="tangent"):
        op(Tensor(1.0))
    check(op(d), expected)


def band(n):
    offsets = [0]
    cols = []
    for i in range(n):
        cols.extend(range(max(i - 1, 0), min(i + 2, n)))
        offsets.append(len(cols))
    return SparsityPattern(n, n, offsets, cols)


@pytest.mark.parametrize("n", [2, 3, 16])
def test_coloring_reconstructs_banded_hessian_and_keeps_higher_orders(n):
    x = np.arange(n, dtype="float64") / n
    v = x + 1
    point = Tensor.from_numpy(x)
    pattern = band(n)
    assert pattern.colors == min(n, 3)

    def objective(t):
        delta = t[1:] - t[:-1]
        return (t * t * t).sum() + 0.5 * delta.square().sum()

    a = np.diff(np.eye(n), axis=0)
    expected = np.diag(6 * x) + a.T @ a
    compressed = sparse_hessian(objective, point, pattern=pattern)
    assert isinstance(compressed, SparseDerivative)
    assert compressed.sweeps == pattern.colors + 2
    assert compressed.pattern.columns == pattern.columns
    assert compressed.pattern.row_ptr == pattern.row_ptr
    assert compressed.nnz == 3 * n - 2
    discovered = sparse_hessian(objective, point)
    assert discovered.sweeps == n
    for m in [compressed, discovered]:
        assert m.shape == (n, n)
        np.testing.assert_allclose(m.to_dense(max_bytes=8 * n * n).numpy(), expected)
        np.testing.assert_allclose(m.matvec(Tensor.from_numpy(v)).numpy(), expected @ v)
        np.testing.assert_allclose(
            m.transpose_matvec(Tensor.from_numpy(v)).numpy(), expected.T @ v
        )
        with pytest.raises(ValueError, match="max_bytes"):
            m.to_dense(max_bytes=8 * n * n - 1)
    with pytest.raises(ValueError, match="verification"):
        sparse_hessian(objective, point, pattern=SparsityPattern.diagonal(n))
    third = grad(lambda t: sparse_hessian(objective, t, pattern=pattern).values.sum())(
        point
    )
    np.testing.assert_array_equal(third.numpy(), np.full(n, 6.0))


def test_rectangular_csr_orientation_and_outer_derivatives():
    x = Tensor([[0.0, 1.0], [2.0, 3.0]]).t()
    # Logical order is 0, 2, 1, 3.
    pattern = SparsityPattern(2, 4, [0, 2, 4], [0, 1, 2, 3])

    def f(z):
        return z.square().sum(1)

    j = sparse_jacobian(f, x, pattern=pattern, verify=False)
    assert j.sweeps == 1 and j.nnz == 4
    np.testing.assert_array_equal(j.values.numpy(), [0.0, 4.0, 2.0, 6.0])
    np.testing.assert_array_equal(
        j.to_dense().numpy(), [[0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 2.0, 6.0]]
    )
    assert sparse_jacobian(f, x).nnz == 3
    dx = grad(lambda t: sparse_jacobian(f, t, pattern=pattern).values.sum())(x)
    np.testing.assert_array_equal(dx.numpy(), np.full((2, 2), 2.0))
    v = Tensor([[3.0, -2.0], [1.0, -1.0]])
    dx, dv = grad(
        lambda a, b: gauss_newton_product(Tensor.square, a, b).sum(), argnums=(0, 1)
    )(x, v)
    np.testing.assert_array_equal(dx.numpy(), 8 * x.numpy() * v.numpy())
    np.testing.assert_array_equal(dv.numpy(), 4 * x.numpy() ** 2)


def test_bad_signatures_empty_dimensions_and_callback_recovery():
    x = Tensor([2.0, 3.0])
    for ptr, cols in [
        ([0, 1], [1]),
        ([0, 2, 1], [0]),
        ([0, 2, 2], [1, 1]),
        ([0, 1, 1], [2]),
    ]:
        with pytest.raises(ValueError, match="CSR"):
            SparsityPattern(2, 2, ptr, cols)
    with pytest.raises(ValueError, match="pattern shape"):
        sparse_jacobian(Tensor.square, x, pattern=SparsityPattern.diagonal(3))
    with pytest.raises(ValueError, match="mode"):
        fisher_operator(Tensor.square, x, mode="missing")
    with pytest.raises(ValueError, match="axis"):
        fisher_operator(Tensor.sum, x, mode="categorical")
    with pytest.raises(ValueError, match="sample"):
        fisher_operator(Tensor.square, x.reshape((1, 2)))
    with pytest.raises(ValueError, match="observation"):
        fisher_operator(Tensor.square, Tensor.zeros((0,)))

    def fail(t):
        raise KeyError("unavailable residual")

    with pytest.raises(KeyError, match="unavailable residual"):
        sparse_hessian(fail, x)
    empty = Tensor.zeros((0,))
    assert sparse_jacobian(Tensor.square, empty).to_dense().shape == (0, 0)
    assert sparse_hessian(lambda t: t.square().sum(), empty).shape == (0, 0)
    np.testing.assert_array_equal(
        gauss_newton_product(Tensor.square, x, x).numpy(), 4 * x.numpy() ** 3
    )


def test_categorical_fisher_matches_jax_hessian_at_fixed_distribution():
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        x = np.array([0.3, -0.5, 1.25])
        v = np.array([1.0, -1.5, 2.0])

        def logits(z):
            return z * z + z

        p = jax.nn.softmax(logits(x))
        h = jax.hessian(lambda z: -(p * jax.nn.log_softmax(logits(z))).sum())(x)
        product = fisher_vector_product(
            logits, Tensor.from_numpy(x), Tensor.from_numpy(v), mode="categorical"
        )
        np.testing.assert_allclose(
            product.numpy(), np.asarray(h) @ v, rtol=1e-12, atol=1e-12
        )
