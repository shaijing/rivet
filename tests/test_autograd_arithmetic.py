"""Broadcast reductions, scalar dispatch and division in the Rust tape."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_binary_operations_broadcast_and_reduce_each_axis_once(dtype):
    a = np.array([[2.0], [4.0]], dtype=dtype)
    b = np.array([1.0, 2.0, 4.0], dtype=dtype)
    x = Tensor.from_numpy(a).require_grad()
    y = Tensor.from_numpy(b).require_grad()
    z = x * y - x / y + y
    np.testing.assert_array_equal(z.detach().numpy(), a * b - a / b + b)
    seed = np.arange(6, dtype=dtype).reshape(3, 2).T
    z.backward(Tensor.from_numpy(seed.T).transpose(0, 1))
    np.testing.assert_array_equal(
        x.grad.numpy(), (seed * (b - 1 / b)).sum(axis=1, keepdims=True)
    )
    np.testing.assert_array_equal(
        y.grad.numpy(), (seed * (a + a / b**2 + 1)).sum(axis=0)
    )
    assert x.grad.dtype == y.grad.dtype == dtype
    with no_grad():
        assert not (x * y - y / x).requires_grad


@pytest.mark.parametrize(
    "shape,expanded",
    [
        ((), (2, 3)),
        ((3,), (0, 3)),
        ((1,), (2, 0)),
        ((1, 1, 2), (4, 1, 3, 2)),
        ((1, 3, 1), (2, 5, 3, 4)),
        ((0, 1), (3, 0, 2)),
    ],
)
def test_explicit_broadcast_gradients(shape, expanded):
    x = Tensor.ones(shape, dtype="float64")
    y, pb = vjp(lambda t: t.broadcast_to(expanded), x)
    assert y.same_storage(x)
    seed = np.arange(np.prod(expanded), dtype=np.float64).reshape(expanded)
    actual = pb(Tensor.from_numpy(seed)).numpy()
    leading = len(expanded) - len(shape)
    axes = tuple(
        i for i in range(len(expanded)) if i < leading or shape[i - leading] == 1
    )
    np.testing.assert_array_equal(
        actual, seed.sum(axis=axes, keepdims=True).reshape(shape)
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scalars_and_repeated_paths(dtype):
    x = Tensor([2.0, 4.0], dtype=dtype)

    def loss(t):
        return (-((7 - (t * 2 + 5)) / 2 - 8 / t) - 3).sum()

    np.testing.assert_array_equal(grad(loss)(x).numpy(), [-1.0, 0.5])
    np.testing.assert_array_equal(
        grad(lambda t: (2 + 3 * t).sum())(x).numpy(), [3.0, 3.0]
    )
    np.testing.assert_array_equal(
        grad(lambda t: (t / t + t - t).sum())(x).numpy(), [0.0, 0.0]
    )
    np.testing.assert_allclose(
        grad(lambda t: t.rsub_scalar(7).rdiv_scalar(9).sum())(x).numpy(),
        np.array([9 / 25, 1], dtype=dtype),
    )


def test_division_by_signed_zero_and_untracked_operands():
    x = Tensor([1.0, 1.0], dtype="float64").require_grad()
    y = Tensor([0.0, -0.0], dtype="float64")
    output = x / y
    assert x.is_uniquely_owned() and not y.is_uniquely_owned()
    output.sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [np.inf, -np.inf])
    del output
    assert y.is_uniquely_owned()
    np.testing.assert_array_equal(
        grad(lambda t: (x / t).sum())(y).numpy(), [-np.inf, -np.inf]
    )
