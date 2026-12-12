"""Adjoints of scaled matrix copies and symmetric rank updates."""

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, jvp, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("transpose", [False, True])
def test_matrix_copy_noncontiguous_and_inactive_scale(dtype, transpose):
    x = Tensor([[1, 2], [3, 4], [5, 6]], dtype=dtype).t()

    def copy(t):
        return linalg.matrix_copy(t, transpose=transpose, alpha=-2)

    y, dy = jvp(copy, x, x)
    assert not y.same_storage(x)
    expected = -2 * (x.numpy().T if transpose else x.numpy())
    np.testing.assert_array_equal(y.numpy(), expected)
    np.testing.assert_array_equal(dy.numpy(), expected)
    np.testing.assert_array_equal(vjp(copy, x)[1](y).numpy(), 4 * x.numpy())
    df = grad(lambda t: copy(t).square().sum())
    np.testing.assert_array_equal(
        grad(lambda t: df(t).sum())(x).numpy(), 8 * np.ones(x.shape)
    )
    zero = 1e-55 if dtype == "float32" else 0.0
    bad = Tensor(np.full(x.shape, np.nan).tolist(), dtype=dtype)

    def inactive(t):
        return linalg.matrix_copy(t, transpose=transpose, alpha=zero)

    for result in jvp(inactive, bad, bad):
        np.testing.assert_array_equal(result.numpy(), np.zeros(y.shape))
    seed = bad.t() if transpose else bad
    np.testing.assert_array_equal(
        vjp(inactive, bad)[1](seed).numpy(), np.zeros(x.shape)
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("kind", ["rank1", "rank2", "rank2k", "rank2k_transposed"])
def test_factor_and_triangle_derivatives(dtype, upper, kind):
    c = np.array([[1.0, 2.0], [np.nan, 3.0]], dtype=dtype)
    g = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
    x = np.array([[1, 2, 3], [-2, -1, 0]], dtype=dtype)
    y = np.array([[3, 4, 5], [2, 1, 0]], dtype=dtype)
    if not upper:
        c = c.T
    vector = kind in ("rank1", "rank2")
    transpose = kind == "rank2k_transposed"
    if vector:
        x, y = x[:, :1], y[:, :1]
    if kind == "rank1":
        y = x

    def orient(t):
        if vector:
            return t[:, 0]
        return t.T if transpose else t

    def operand(t):
        value = Tensor.from_numpy(t.copy())
        if vector:
            return value[:, 0]
        return value.t() if transpose else value

    def apply(add, a, *others):
        options = {"upper": upper, "alpha": -2, "beta": 3}
        if kind == "rank1":
            return linalg.symmetric_rank1_update(add, a, **options)
        if kind == "rank2":
            return linalg.symmetric_rank2_update(add, a, *others, **options)
        return linalg.symmetric_rank2k_update(
            add, a, *others, transpose=transpose, **options
        )

    inputs = (Tensor.from_numpy(c.copy()), operand(x))
    if kind != "rank1":
        inputs += (operand(y),)
    z, dz = jvp(apply, inputs, inputs)
    symmetric = np.array([[1, 2], [2, 3]], dtype=dtype)
    term = x @ y.T
    if kind != "rank1":
        term = term + term.T
    np.testing.assert_array_equal(z.numpy(), 3 * symmetric - 2 * term)
    np.testing.assert_array_equal(dz.numpy(), 3 * symmetric - 4 * term)
    seed = Tensor.from_numpy(g)
    gradients = vjp(apply, *inputs)[1](seed)
    dc = np.triu(g) + np.triu(g.T, 1) if upper else np.tril(g) + np.tril(g.T, -1)
    np.testing.assert_array_equal(gradients[0].numpy(), 3 * dc)
    np.testing.assert_array_equal(gradients[1].numpy(), orient(-2 * (g + g.T) @ y))
    if kind != "rank1":
        np.testing.assert_array_equal(gradients[2].numpy(), orient(-2 * (g + g.T) @ x))

        def repeated(t):
            return (apply(inputs[0], t, t) * seed).sum()

        expected = orient(-4 * (g + g.T) @ np.ones_like(x))
        np.testing.assert_array_equal(
            grad(lambda t: grad(repeated)(t).sum())(inputs[1]).numpy(), expected
        )


def test_zero_coefficients_and_empty_k_never_read_ignored_values():
    c = Tensor([[np.nan, np.nan], [np.nan, np.nan]])
    x = Tensor([[np.nan] * 3] * 2)

    def f(add, t):
        return linalg.symmetric_rank2k_update(add, t, t, alpha=0, beta=0)

    for t in (*jvp(f, (c, x), (c, x)), *vjp(f, c, x)[1](c)):
        np.testing.assert_array_equal(t.numpy(), np.zeros(t.shape))
    empty = Tensor.zeros((2, 0), dtype=c.dtype)
    dc = grad(
        lambda t: linalg.symmetric_rank2k_update(t, empty, empty, alpha=np.nan).sum()
    )(c)
    np.testing.assert_array_equal(dc.numpy(), [[1, 0], [2, 1]])
