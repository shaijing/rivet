"""Matrix pullbacks and a two-parameter training loop."""

import numpy as np
import pytest

from rivet import Tensor, linalg
from rivet.autograd import grad, no_grad, value_and_grad


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_linear_regression_training(dtype):
    x = np.array([[1, 2], [2, -1], [0, 1]], dtype=dtype)
    y = np.array([[1, 1], [1, -1], [2, 0]], dtype=dtype)
    features = Tensor.from_numpy(x)
    targets = Tensor.from_numpy(y)
    w = Tensor([[1, -1], [2, 0]], dtype=dtype).require_grad()
    b = Tensor([1, -1], dtype=dtype).require_grad()

    def loss(weights, bias):
        return ((features @ weights + bias - targets).square()).mean()

    evaluate = value_and_grad(loss, argnums=(0, 1))
    last = float("inf")
    for _ in range(12):
        value, (dw, db) = evaluate(w, b)
        assert w.grad is None and b.grad is None
        assert value.item() < last
        last = value.item()
        residual = x @ w.detach().numpy() + b.detach().numpy() - y
        np.testing.assert_allclose(last, np.mean(residual**2), rtol=1e-6)
        expected = (
            2 * x.T @ residual / residual.size,
            2 * residual.sum(axis=0) / residual.size,
        )
        loss(w, b).backward()
        for result, reference in zip(
            (dw, db, w.grad, b.grad), expected * 2, strict=True
        ):
            np.testing.assert_allclose(result.numpy(), reference, rtol=2e-6, atol=2e-7)
        with no_grad():
            w, b = w - 0.05 * w.grad, b - 0.05 * b.grad
        assert not w.requires_grad and not b.requires_grad
        w, b = w.require_grad(), b.require_grad()
        assert w.is_leaf and b.is_leaf


def test_matrix_apis_and_captured_numpy_constant():
    a = np.array([[1, 2], [3, 4]], dtype="float64")
    x = Tensor.from_numpy(a)
    v = Tensor([1.0, 2.0], dtype="float64")
    for product in [
        lambda m: x @ m,
        lambda m: x.matmul(m),
        lambda m: linalg.matmul(a, m),
    ]:
        np.testing.assert_array_equal(
            grad(lambda m, product=product: product(m).sum())(x).numpy(),
            [[4.0, 4.0], [6.0, 6.0]],
        )
    for product in [lambda t: x.mv(t), lambda t: linalg.mv(a, t), lambda t: x @ t]:
        np.testing.assert_array_equal(
            grad(lambda t, product=product: product(t).sum())(v).numpy(), [4.0, 6.0]
        )
    for product in [lambda t: t.dot(t), lambda t: linalg.dot(t, t), lambda t: t @ t]:
        np.testing.assert_array_equal(grad(product)(v).numpy(), [2.0, 4.0])
    x = x.require_grad()
    (x @ x).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [[7.0, 11.0], [9.0, 13.0]])


@pytest.mark.parametrize(
    "left,right",
    [
        ((3,), (3,)),
        ((3,), (3, 4)),
        ((2, 3), (3,)),
        ((2, 3), (3, 4)),
        ((3,), (2, 3, 4)),
        ((2, 4, 3), (3,)),
        ((2, 1, 4, 3), (1, 5, 3, 2)),
        ((2, 0), (0, 3)),
        ((0, 3), (3, 4)),
        ((0,), (0,)),
        ((0, 3, 2), (1, 2, 4)),
        ((0,), (0, 2)),
        ((1, 2, 3), (0, 3, 4)),
    ],
)
def test_strided_batched_vjp(left, right):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(99)

    def make(shape):
        a = rng.normal(size=shape[::-1])
        t = Tensor.from_numpy(a)
        if t.ndim > 1:
            t = t.permute(list(reversed(range(t.ndim))))
        return t, torch.from_numpy(a.T)

    a, ta = make(left)
    b, tb = make(right)
    a, b = a.require_grad(), b.require_grad()
    y = a @ b
    ty = ta.requires_grad_() @ tb.requires_grad_()
    assert y.shape == tuple(ty.shape)
    seed, tseed = make(y.shape)
    y.backward(seed)
    ty.backward(tseed)
    for got, want in [(y.detach(), ty.detach()), (a.grad, ta.grad), (b.grad, tb.grad)]:
        np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-11, atol=1e-12)
