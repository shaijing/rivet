"""NaN-aware reductions preserve primal conventions and mask derivatives."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, jvp, no_grad, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nan_to_num_masks_nonfinite_directions_and_seeds(dtype):
    x = Tensor([[np.nan, 2, np.inf], [-np.inf, 0, -3]], dtype=dtype).t()
    d = Tensor([[np.nan, 4, -np.inf], [np.nan, 5, 6]], dtype=dtype).t()

    def f(t):
        return t.nan_to_num(nan=-1, posinf=7, neginf=-9)

    y, dy = jvp(f, x, d)
    np.testing.assert_array_equal(y.numpy(), [[-1, -9], [2, 0], [7, -3]])
    expected = [[0, 0], [4, 5], [0, 6]]
    np.testing.assert_array_equal(dy.numpy(), expected)
    np.testing.assert_array_equal(vjp(f, x)[1](d).numpy(), expected)
    df = grad(lambda t: f(t).square().sum())
    np.testing.assert_array_equal(
        grad(lambda t: df(t).sum())(x).numpy(), [[0, 0], [2, 2], [0, 2]]
    )
    with no_grad():
        assert not f(x.require_grad()).requires_grad


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize(
    ("op", "primal", "push", "pull"),
    [
        ("nan_sum", [12, 0], 20, [0, 8, 8, 8, 8]),
        ("nan_mean", [3, np.nan], 5, [0, 2, 2, 2, 2]),
        ("nan_min", [2, np.nan], 3, [0, 4, 4, 0, 0]),
        ("nan_max", [4, np.nan], 7, [0, 0, 0, 4, 4]),
    ],
)
def test_strided_ties_and_all_nan_lanes(dtype, keepdim, op, primal, push, pull):
    x = Tensor([[np.nan, 2, 2, 4, 4], [np.nan] * 5], dtype=dtype).t()
    d = Tensor([[np.nan, 2, 4, 6, 8], [np.nan] * 5], dtype=dtype).t()

    def f(t):
        return getattr(t, op)(dim=-2, keepdim=keepdim)

    y, dy = jvp(f, x, d)
    assert y.shape == ((1, 2) if keepdim else (2,))
    np.testing.assert_array_equal(y.numpy().reshape(-1), primal)
    np.testing.assert_array_equal(dy.numpy().reshape(-1), [push, 0])
    seed = Tensor([8, np.nan], dtype=dtype).reshape(y.shape)
    dx = vjp(f, x)[1](seed)
    np.testing.assert_array_equal(dx.t().numpy(), [pull, [0] * 5])
    # Differentiate the masked adjoint with respect to its seed.
    dg = grad(lambda g: (vjp(f, x)[1](g) * d.nan_to_num()).sum())(seed)
    np.testing.assert_array_equal(dg.numpy(), dy.numpy())


def test_empty_reductions_and_empty_batches():
    x = Tensor.zeros((2, 0), dtype="float64").require_grad()
    for f in (Tensor.nan_min, Tensor.nan_max):
        with pytest.raises(RuntimeError, match="empty"):
            f(x)
    for f in (Tensor.nan_sum, Tensor.nan_mean):
        y, dy = jvp(f, x, x)
        if f is Tensor.nan_sum:
            np.testing.assert_array_equal(y.numpy(), [0, 0])
        else:
            assert np.isnan(y.numpy()).all()
        np.testing.assert_array_equal(dy.numpy(), [0, 0])
        assert vjp(f, x)[1](dy).shape == x.shape
    for f in (Tensor.nan_min, Tensor.nan_max, Tensor.nan_sum, Tensor.nan_mean):
        batch = x.t()
        y, pull = vjp(f, batch)
        assert y.shape == (0,) and pull(y).shape == batch.shape


def test_infinity_signed_zero_ties_and_zero_stride():
    x = Tensor(
        [[np.nan, np.inf, np.inf, -np.inf, -np.inf], [np.nan, -0.0, 0.0, 0.0, -0.0]]
    )
    for f, expected in [
        (Tensor.nan_max, [0, 0.5, 0.5, 0, 0]),
        (Tensor.nan_min, [0, 0, 0, 0.5, 0.5]),
    ]:
        dx = grad(lambda t, f=f: f(t).sum())(x)
        np.testing.assert_array_equal(
            dx.numpy(), [expected, [0, 0.25, 0.25, 0.25, 0.25]]
        )
    base = Tensor([[np.nan], [4.0]])
    for op in (Tensor.nan_min, Tensor.nan_max, Tensor.nan_mean):
        g = grad(lambda t, op=op: op(t.broadcast_to((2, 4))).sum())(base)
        np.testing.assert_array_equal(g.numpy(), [[0.0], [1.0]])
