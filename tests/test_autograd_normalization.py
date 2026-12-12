"""A fused feature normalization must differentiate all tracked argument positions."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad, no_grad, value_and_grad


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("constant", [False, True])
def test_feature_norm_strided_vjp_and_broadcast_parameters(center, dtype, constant):
    rng = np.random.default_rng(117)
    values = rng.normal(size=(2, 3, 4)).astype(dtype)
    if constant:
        values.fill(2.0)
    x = Tensor.from_numpy(values).transpose(1, 2).require_grad()
    values = values.transpose(0, 2, 1).astype("float64")
    weights = np.array([[1.5, -0.75, 0]], dtype=dtype)
    offsets = np.array([[1], [2], [3], [4]], dtype=dtype)
    w, b = (
        Tensor.from_numpy(weights).require_grad(),
        Tensor.from_numpy(offsets).require_grad(),
    )
    seed = Tensor.from_numpy(rng.normal(size=(3, 2, 4)).astype(dtype)).permute(
        (1, 2, 0)
    )
    eps = 0.25
    if center:
        y = x.layer_norm((4, 3), weight=w, bias=b, eps=eps)
    else:
        y = x.rms_norm((4, 3), weight=w, eps=eps)
    y.backward(seed)
    axes = (-2, -1)
    shifted = values - values.mean(axis=axes, keepdims=True) if center else values
    inv = 1 / np.sqrt(np.mean(shifted**2, axis=axes, keepdims=True) + eps)
    z = shifted * inv
    g = seed.numpy().astype("float64")
    h = g * weights
    dx = (
        h
        - (h.mean(axis=axes, keepdims=True) if center else 0)
        - z * (h * z).mean(axis=axes, keepdims=True)
    ) * inv
    dw = (g * z).sum(axis=(0, 1), keepdims=False)[None, :]
    tolerances = {
        "atol": 2e-6 if dtype == "float32" else 1e-12,
        "rtol": 2e-6 if dtype == "float32" else 1e-12,
    }
    for actual, expected in [
        (y.detach(), z * weights + (offsets if center else 0)),
        (x.grad, dx),
        (w.grad, dw),
    ]:
        assert actual.dtype == dtype and actual.shape == expected.shape
        np.testing.assert_allclose(actual.numpy(), expected, **tolerances)
    if center:
        np.testing.assert_allclose(
            b.grad.numpy(), g.sum(axis=(0, 2))[:, None], **tolerances
        )
    else:
        assert b.grad is None


@pytest.mark.parametrize("center", [True, False])
def test_feature_norm_matches_composed_rule(center):
    x = Tensor([[1.0, 3.0, 5.0], [7.0, 4.0, 1.0]], dtype="float64")
    w = Tensor([0.25, 1.0, 1.5], dtype="float64")

    def fused(t, scale):
        y = (
            t.layer_norm(3, scale, eps=1e-5)
            if center
            else t.rms_norm(3, scale, eps=1e-5)
        )
        return y.square().sum()

    def composed(t, scale):
        shifted = t - t.mean(-1, keepdim=True) if center else t
        denom = ((shifted.square().mean(-1, keepdim=True) + 1e-5).log() * 0.5).exp()
        return (shifted / denom * scale).square().sum()

    a, da = value_and_grad(fused, argnums=(0, 1))(x, w)
    b, db = value_and_grad(composed, argnums=(0, 1))(x, w)
    for actual, expected in zip((a, *da), (b, *db), strict=True):
        np.testing.assert_allclose(
            actual.numpy(), expected.numpy(), atol=1e-12, rtol=1e-12
        )


def test_layer_norm_bias_only_and_epsilon():
    x = Tensor.ones((3, 4))
    b = Tensor.ones(())
    np.testing.assert_array_equal(
        grad(lambda t: x.layer_norm(4, bias=t).sum())(b).numpy(), 12.0
    )
    for eps in [0.0, -1.0, np.inf, np.nan]:
        with pytest.raises(ValueError):
            grad(lambda t, eps=eps: t.rms_norm(4, eps=eps).sum())(x)
    with no_grad():
        assert not x.require_grad().layer_norm(4, bias=b.require_grad()).requires_grad
