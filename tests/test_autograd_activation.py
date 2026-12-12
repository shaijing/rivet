"""Selection and activation pullbacks over logical views and broadcast inputs."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, vjp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_masked_branches_and_broadcast(dtype):
    x = Tensor([[1.0], [-2.0]], dtype=dtype)
    y = Tensor([1.0, 2.0, 3.0], dtype=dtype)
    mask = Tensor([[0, 1], [2, 0], [255, 0]], dtype="uint8").transpose(0, 1)
    weights = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)

    def loss(a, b):
        return (mask.where_cond(a, b) * weights).sum()

    da, db = grad(loss, argnums=(0, 1))(x, y)
    np.testing.assert_array_equal(da.numpy(), [[5.0], [4.0]])
    np.testing.assert_array_equal(db.numpy(), [1.0, 5.0, 6.0])
    repeated = grad(lambda a: mask.where_cond(a, a).sum())(x)
    np.testing.assert_array_equal(repeated.numpy(), [[3.0], [3.0]])
    assert not mask.requires_grad and mask.grad is None
    a = x.require_grad()
    b = Tensor([np.nan, np.nan, np.nan], dtype=dtype).require_grad()
    positive = a > 0
    assert positive.dtype == "uint8" and not positive.requires_grad
    out = positive.where_cond(a, b)
    np.testing.assert_array_equal(out.detach().numpy()[0], [1.0] * 3)
    out.backward(Tensor([[np.nan, np.inf, 1.0], [1.0, 2.0, 3.0]], dtype=dtype))
    np.testing.assert_array_equal(a.grad.numpy(), [[np.nan], [0.0]])
    np.testing.assert_array_equal(b.grad.numpy(), [1.0, 2.0, 3.0])
    assert positive.grad is None
    with no_grad():
        assert not mask.where_cond(a, b).requires_grad


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_pointwise_functions(dtype):
    raw = np.array([[0.25, 0.5], [1.0, 2.0]], dtype=dtype)
    seed = Tensor.from_numpy(raw).transpose(0, 1)
    x = Tensor.from_numpy(raw).transpose(0, 1)
    np.testing.assert_allclose(
        grad(lambda t: t.exp().sum())(x).numpy(), np.exp(raw.T), rtol=2e-7
    )
    _, apply = vjp(Tensor.log, x)
    np.testing.assert_allclose(apply(seed).numpy(), np.ones_like(raw))
    a = Tensor([-4.0, -0.0, 0.0, 3.0], dtype=dtype).require_grad()
    a.relu().backward(Tensor([np.nan, 2.0, np.inf, 4.0], dtype=dtype))
    np.testing.assert_array_equal(a.grad.numpy(), [0.0, 0.0, 0.0, 4.0])
    with no_grad():
        for operation in (Tensor.exp, Tensor.log, Tensor.relu, Tensor.softmax):
            assert not operation(a).requires_grad


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("axis", [0, -2, -1])
def test_softmax_vjp_matches_analytic_gradient(dtype, axis):
    rng = np.random.default_rng(42)
    logits, seed = (rng.normal(size=(2, 3, 4)).astype(dtype) for _ in range(2))
    x = Tensor.from_numpy(logits).transpose(0, 1)
    g = Tensor.from_numpy(seed).transpose(0, 1)
    value, pullback = vjp(lambda t: t.softmax(axis), x)
    result = pullback(g).numpy()
    a = logits.swapaxes(0, 1).astype("float64")
    p = np.exp(a - a.max(axis, keepdims=True))
    p /= p.sum(axis, keepdims=True)
    expected = p * (g.numpy() - (g.numpy() * p).sum(axis, keepdims=True))
    tolerance = 2e-7 if dtype == "float32" else 2e-15
    np.testing.assert_allclose(value.numpy(), p, atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(result, expected, atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(result.sum(axis), 0, atol=tolerance)
    np.testing.assert_allclose(pullback(value.ones_like()).numpy(), 0, atol=tolerance)


def test_softmax_saturation_and_empty_lanes():
    x = Tensor([[1e4, -1e4], [np.inf, np.inf], [-np.inf, -np.inf]], dtype="float64")
    _, pullback = vjp(Tensor.softmax, x)
    seed = Tensor([[1.0, 3.0]] * 3, dtype="float64")
    np.testing.assert_array_equal(
        pullback(seed).numpy(), [[0, 0], [-0.5, 0.5], [-0.5, 0.5]]
    )
    empty = Tensor.zeros((2, 0, 4))
    assert grad(lambda t: t.softmax(1).sum())(empty).shape == empty.shape
